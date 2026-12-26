//! One Transformer training job on an hmmly-ml engine: the examples, the
//! job's checkpoint files, the settings that change while it runs, cancelling
//! and the progress it reports.
use crate::codec_training_data::TrainingExample;
use crate::model_store::{self, Sink};
use anyhow::{anyhow, Context, Result};
use hmmly_ml_audio::{
    artifact::{self, MusicTransformer},
    config::CODEBOOKS,
    train::{self, Data, Event, Example, RunEnd, Settings, TrainEngine},
};
use hmmly_ml_session::{ArtifactStore, SessionError};
use serde_json::{json, Value};
use std::{
    cell::{Cell, RefCell},
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

const CANCEL_POLL: Duration = Duration::from_millis(250);

/// The checkpoints of one job: its model and optimizer state, each an artifact
/// whose version is the step. Only the newest is kept.
pub(crate) struct Checkpoints<'a> {
    pub(crate) store: &'a dyn ArtifactStore,
    pub(crate) job: &'a str,
}

impl Checkpoints<'_> {
    /// The step of the newest checkpoint whose two files were both written.
    fn latest_step(&self) -> Result<Option<u32>> {
        // The model is written last.
        model_store::latest(self.store, &model_store::checkpoint_id(self.job)?)
    }

    /// Whether the job has what resuming needs.
    pub(crate) fn can_resume(&self) -> Result<bool> {
        let Some(step) = self.latest_step()? else {
            return Ok(false);
        };
        let optimizer = model_store::optimizer_id(self.job)?;
        Ok(self.store.open(&optimizer, step).is_ok())
    }

    /// Writes both files of a step, then removes every other version, also
    /// what a save that was cut off left behind.
    fn save(
        &self,
        step: u64,
        model: &MusicTransformer,
        optimizer: impl FnOnce(&mut BufWriter<Sink>) -> Result<()>,
    ) -> Result<()> {
        let step = u32::try_from(step).context("Too many steps for a checkpoint.")?;
        let weights = model_store::checkpoint_id(self.job)?;
        let state = model_store::optimizer_id(self.job)?;
        // Versions are immutable; a run that was cut off may have left one.
        for id in [&weights, &state] {
            match self.store.delete_version(id, step) {
                Ok(()) | Err(SessionError::NotFound) => {}
                Err(error) => return Err(error.into()),
            }
        }
        model_store::put(self.store, &state, step, optimizer)?;
        model_store::put(self.store, &weights, step, |sink| Ok(model.save(sink)?))?;
        for id in [&weights, &state] {
            model_store::keep_only(self.store, id, step)?;
        }
        Ok(())
    }
}

pub(crate) fn load_model(source: impl Read) -> Result<MusicTransformer> {
    artifact::load(BufReader::new(source)).context("Cannot load the model.")
}

/// Writes through a temporary file, so a reader never sees half of one.
pub(crate) fn replace(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let temporary = path.with_extension("tmp");
    let mut sink = BufWriter::new(File::create(&temporary)?);
    write(&mut sink)?;
    sink.flush()?;
    fs::rename(&temporary, path)?;
    Ok(())
}

/// The model a run starts from: the job's checkpoint with its optimizer state
/// when resuming, the model's weights otherwise.
pub(crate) fn starting_point<O>(
    weights: &[u8],
    checkpoints: &Checkpoints<'_>,
    resume: bool,
    load_optimizer: impl FnOnce(&MusicTransformer, BufReader<Box<dyn Read + Send>>) -> Result<O>,
) -> Result<(MusicTransformer, Option<O>)> {
    if !resume {
        return Ok((load_model(weights)?, None));
    }
    let step = checkpoints
        .latest_step()?
        .context("This job has no checkpoint.")?;
    let store = checkpoints.store;
    let id = model_store::checkpoint_id(checkpoints.job)?;
    let model = load_model(model_store::open(store, &id, step)?)?;
    let id = model_store::optimizer_id(checkpoints.job)?;
    let state = model_store::open(store, &id, step).context("Cannot open the optimizer state.")?;
    let optimizer = load_optimizer(&model, BufReader::new(state))?;
    Ok((model, Some(optimizer)))
}

/// The examples of one split, as hmmly-ml takes them.
pub(crate) fn examples(prepared: &[TrainingExample], split: &str) -> Result<Vec<Example>> {
    prepared
        .iter()
        .filter(|e| e.split == split)
        .map(|e| {
            Ok(Example {
                item_id: e.item_id.clone(),
                chunk_index: u32::try_from(e.chunk_index)
                    .map_err(|_| anyhow!("Too many chunks in one recording."))?,
                input: e.input_ids.clone(),
                labels: e.labels.clone(),
                mask: e.loss_mask.iter().map(|&m| m != 0).collect(),
            })
        })
        .collect()
}

/// The scale to decode the trained model's audio with.
pub(crate) fn decode_scale(prepared: &[TrainingExample]) -> f32 {
    let scales: Vec<f32> = prepared
        .iter()
        .filter(|e| e.split == "train")
        .flat_map(|e| e.segment_scales.iter().map(|&s| s as f32))
        .collect();
    train::decode_scale(&scales)
}

/// Runs `engine` until its epochs are done or `cancelled` says so.
/// `settings` is read before every step, which waits while `paused` says so;
/// `report` gets every status.
pub(crate) fn run(
    engine: &mut impl TrainEngine,
    data: Data<'_>,
    checkpoints: &Checkpoints<'_>,
    settings: impl Fn() -> Option<Settings>,
    cancelled: impl Fn() -> bool + Sync,
    paused: impl Fn() -> bool,
    report: impl Fn(&str, Value),
) -> Result<RunEnd> {
    let started = Instant::now();
    let total = data.train.len();
    // A step takes a chunk on each card; the speed is told in codec tokens.
    let example_tokens =
        data.train.iter().map(|e| e.input.len()).sum::<usize>() * CODEBOOKS / total.max(1);
    // Set before every step, so that checkpoints and validation do not count.
    let step_started = Cell::new(Instant::now());
    let mut step_time = Duration::ZERO;
    let mut chunks_timed = 0usize;
    // Chunks of the current epoch before this step.
    let mut before = 0usize;
    let current = Cell::new(Settings::default().updated(settings().unwrap_or_default()));
    let progress = RefCell::new(json!({
        "device": "cuda", "step": null, "completed_chunks": 0, "total_chunks": null,
        "checkpoint_step": null, "checkpoint_artifact": null, "loss": null, "validation_loss": null,
        "chunks_per_epoch": total,
    }));
    let send = |state: &str| {
        let mut status = progress.borrow().clone();
        let now = current.get();
        set_field(
            &mut status,
            "settings",
            json!({
                "epochs": now.epochs, "learning_rate": now.learning_rate, "checkpoint_every": now.checkpoint_every,
            }),
        );
        set_field(
            &mut status,
            "elapsed_seconds",
            json!(started.elapsed().as_secs_f64()),
        );
        report(state, status);
    };
    let cancel = AtomicBool::new(cancelled());
    let finished = AtomicBool::new(false);
    let mut last_in_epoch = false;
    send("running");
    let end = std::thread::scope(|scope| {
        // The job store says so; the library takes a flag.
        scope.spawn(|| {
            while !finished.load(Ordering::Acquire) {
                if cancelled() {
                    cancel.store(true, Ordering::Release);
                }
                std::thread::park_timeout(CANCEL_POLL);
            }
        });
        let watcher_done = Finished(&finished);
        let end = pollster::block_on(train::train(
            engine,
            data,
            &mut || {
                if paused() {
                    send("paused");
                    while paused() && !cancel.load(Ordering::Acquire) {
                        std::thread::sleep(CANCEL_POLL);
                    }
                    send("running");
                }
                current.set(
                    current
                        .get()
                        .updated(settings().unwrap_or_else(|| current.get())),
                );
                step_started.set(Instant::now());
                current.get()
            },
            &cancel,
            &mut |event| {
                match event {
                    Event::Step {
                        epoch,
                        done,
                        step,
                        loss,
                    } => {
                        last_in_epoch = done == total;
                        let chunks = done - before;
                        before = if last_in_epoch { 0 } else { done };
                        let seconds = step_started.get().elapsed().as_secs_f64();
                        step_time += step_started.get().elapsed();
                        chunks_timed += chunks;
                        {
                            let completed = (epoch as usize - 1) * total + done;
                            let all = current.get().epochs as usize * total;
                            // Per chunk, so that steps of fewer chunks count as they should.
                            let mean = step_time.as_secs_f64() / chunks_timed.max(1) as f64;
                            let mut p = progress.borrow_mut();
                            set_field(&mut p, "step_seconds", json!(seconds));
                            set_field(
                                &mut p,
                                "tokens_per_second",
                                json!((example_tokens * chunks) as f64 / seconds.max(1e-9)),
                            );
                            set_field(
                                &mut p,
                                "eta_seconds",
                                json!(mean * all.saturating_sub(completed) as f64),
                            );
                            set_field(&mut p, "epoch", json!(epoch));
                            set_field(&mut p, "step", json!(step));
                            set_field(&mut p, "completed_chunks", json!(completed));
                            set_field(&mut p, "total_chunks", json!(all));
                            set_field(&mut p, "loss", json!(loss));
                        }
                        send("running");
                    }
                    Event::Checkpoint { model, optimizer } => {
                        checkpoints
                            .save(optimizer.step, model, |sink| {
                                Ok(train::save_optimizer(optimizer, model, sink)?)
                            })
                            .map_err(|e| format!("Could not save a checkpoint: {e:#}"))?;
                        set_field(
                            &mut progress.borrow_mut(),
                            "checkpoint_step",
                            json!(optimizer.step),
                        );
                        set_field(
                            &mut progress.borrow_mut(),
                            "checkpoint_artifact",
                            json!(model_store::checkpoint_name(checkpoints.job)),
                        );
                        send(if last_in_epoch {
                            "validating"
                        } else {
                            "running"
                        });
                    }
                    Event::Validated { loss, .. } => {
                        last_in_epoch = false;
                        set_field(&mut progress.borrow_mut(), "validation_loss", json!(loss));
                        send("running");
                    }
                }
                Ok(())
            },
        ));
        drop(watcher_done);
        end
    })?;
    if end == RunEnd::Cancelled {
        send("cancelled");
    }
    Ok(end)
}

/// Stops the cancel watcher, also when training unwinds.
struct Finished<'a>(&'a AtomicBool);
impl Drop for Finished<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Set `key` of a JSON object.
pub(crate) fn set_field(object: &mut Value, key: &str, value: Value) {
    if let Some(fields) = object.as_object_mut() {
        fields.insert(key.to_owned(), value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hmmly_ml_audio::config::GeneratorConfig;
    use hmmly_ml_audio::train::CpuTrainer;
    use std::sync::atomic::AtomicU32;

    /// The smallest model the app accepts, trained on the CPU engine.
    #[test]
    fn trains_saves_resumes_and_cancels_a_job() {
        let root = std::env::temp_dir().join(format!("training-job-{}", std::process::id()));
        let jobs = crate::jobs::test_jobs(&root);
        let store = jobs.artifacts();
        let job = Checkpoints {
            store: store.as_ref(),
            job: "job",
        };
        let config = GeneratorConfig {
            layers: 2,
            hidden_size: 128,
            attention_heads: 4,
            feed_forward_size: 128,
            context_frames: 32,
            chunk_frames: 8,
            memory_tokens: 2,
            // Half precision, as a new model on an Ampere card gets.
            precision: hmmly_ml_audio::config::Precision::Bfloat16,
            ..crate::capabilities::example_config()
        };
        // A model the app initialized, as a job finds it.
        let weights = crate::model_store::tests::model_file("tiny", config, 3).unwrap();
        let example = |split: &str| TrainingExample {
            split: split.to_owned(),
            item_id: "a".to_owned(),
            chunk_index: 0,
            input_ids: std::iter::once([1024; 4])
                .chain([[5, 6, 7, 8]; 8])
                .collect(),
            labels: [[5, 6, 7, 8]; 9].to_vec(),
            loss_mask: vec![1, 1, 1, 1, 1, 1, 1, 1, 0],
            segment_scales: vec![0.25],
            ..TrainingExample::default()
        };
        let prepared = [example("train"), example("validation")];
        assert_eq!(decode_scale(&prepared), 0.25);
        let split = (
            examples(&prepared, "train").unwrap(),
            examples(&prepared, "validation").unwrap(),
        );
        let data = Data {
            train: &split.0,
            validation: &split.1,
        };
        let states = RefCell::new(Vec::new());
        let cancelled = AtomicBool::new(false);
        // How often the next run is told to wait.
        let pauses = AtomicU32::new(2);
        let go = |engine: &mut CpuTrainer, epochs| {
            run(
                engine,
                data,
                &job,
                || {
                    Some(Settings {
                        epochs,
                        learning_rate: 1e-3,
                        checkpoint_every: 100,
                    })
                },
                || cancelled.load(Ordering::Acquire),
                || {
                    pauses
                        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                            left.checked_sub(1)
                        })
                        .is_ok()
                },
                |state, status| states.borrow_mut().push((state.to_owned(), status)),
            )
            .unwrap()
        };
        let load = |model: &MusicTransformer, source| Ok(train::load_optimizer(model, source)?);

        assert!(!job.can_resume().unwrap());
        let (model, optimizer) = starting_point(&weights, &job, false, load).unwrap();
        let mut engine = CpuTrainer::new(model, optimizer).unwrap();
        let RunEnd::Completed {
            validation_loss: first,
        } = go(&mut engine, 1)
        else {
            panic!("cancelled")
        };
        assert!(job.can_resume().unwrap());
        assert!(states
            .borrow()
            .iter()
            .any(|(state, _)| state == "validating"));
        let order: Vec<_> = states
            .borrow()
            .iter()
            .map(|(state, _)| state.clone())
            .collect();
        let paused = order.iter().position(|state| state == "paused").unwrap();
        assert_eq!(order[paused + 1], "running");
        let last = states.borrow().last().unwrap().1.clone();
        assert_eq!(
            (last["step"].as_u64(), last["checkpoint_step"].as_u64()),
            (Some(1), Some(1))
        );
        // What training saves, the app still accepts.
        let checkpoint = model_store::checkpoint_id("job").unwrap();
        let mut saved = Vec::new();
        model_store::open(job.store, &checkpoint, 1)
            .unwrap()
            .read_to_end(&mut saved)
            .unwrap();
        assert_eq!(crate::model_store::transformer(&saved).unwrap().0, "tiny");

        let (model, optimizer) = starting_point(&weights, &job, true, load).unwrap();
        let mut engine = CpuTrainer::new(model, optimizer).unwrap();
        assert_eq!(engine.steps(), 1);
        let RunEnd::Completed {
            validation_loss: second,
        } = go(&mut engine, 2)
        else {
            panic!("cancelled")
        };
        assert_eq!(engine.steps(), 3);
        assert!(second < first, "{second} is not below {first}");
        let optimizer_state = model_store::optimizer_id("job").unwrap();
        for id in [&checkpoint, &optimizer_state] {
            assert!(job.store.open(id, 1).is_err());
        }
        // A step whose model was never written is not resumed from.
        model_store::put(job.store, &optimizer_state, 4, |sink| {
            Ok(sink.write_all(b"half")?)
        })
        .unwrap();
        assert_eq!(job.latest_step().unwrap(), Some(3));
        assert!(job.can_resume().unwrap());

        cancelled.store(true, Ordering::Release);
        assert_eq!(go(&mut engine, 1), RunEnd::Cancelled);
        assert_eq!(
            (states.borrow().last().unwrap().0.as_str(), engine.steps()),
            ("cancelled", 3)
        );
        let _ = fs::remove_dir_all(&root);
    }
}
