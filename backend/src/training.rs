//! One Transformer training job on an hmmly-ml engine: the examples, the
//! job's checkpoint files, the settings that change while it runs, cancelling
//! and the progress it reports.
use crate::codec_training_data::TrainingExample;
use anyhow::{anyhow, Context, Result};
use hmmly_ml_audio::{
    artifact::{self, MusicTransformer},
    config::CODEBOOKS,
    train::{self, Data, Event, Example, RunEnd, Settings, TrainEngine},
};
use serde_json::{json, Value};
use std::{
    cell::{Cell, RefCell},
    fs::{self, File},
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

/// Names the step of the last checkpoint whose two files were both written.
const LATEST: &str = "checkpoint.step";
const CANCEL_POLL: Duration = Duration::from_millis(250);

fn checkpoint_file(job: &Path, step: u64) -> PathBuf {
    job.join(format!("checkpoint-{step}.safetensors"))
}

fn optimizer_file(job: &Path, step: u64) -> PathBuf {
    job.join(format!("optimizer-state-{step}.safetensors"))
}

fn latest_step(job: &Path) -> Option<u64> {
    fs::read_to_string(job.join(LATEST)).ok()?.parse().ok()
}

/// Whether a job has what resuming needs.
pub(crate) fn can_resume(job: &Path) -> bool {
    checkpoint_path(job).is_some_and(|model| model.is_file())
        && latest_step(job).is_some_and(|step| optimizer_file(job, step).is_file())
}

/// The model of the last complete checkpoint.
pub(crate) fn checkpoint_path(job: &Path) -> Option<PathBuf> {
    latest_step(job).map(|step| checkpoint_file(job, step))
}

/// Writes both files of a step, then names it, then removes the one before.
fn save_checkpoint(
    job: &Path,
    step: u64,
    model: &MusicTransformer,
    optimizer: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let previous = latest_step(job);
    replace(&optimizer_file(job, step), optimizer)?;
    save_model(model, &checkpoint_file(job, step))?;
    replace(&job.join(LATEST), |sink| Ok(write!(sink, "{step}")?))?;
    if let Some(old) = previous.filter(|&old| old != step) {
        for file in [checkpoint_file(job, old), optimizer_file(job, old)] {
            let _ = fs::remove_file(file);
        }
    }
    Ok(())
}

pub(crate) fn load_model(path: &Path) -> Result<MusicTransformer> {
    let file = File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
    artifact::load(BufReader::new(file)).with_context(|| format!("Cannot load {}", path.display()))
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

pub(crate) fn save_model(model: &MusicTransformer, path: &Path) -> Result<()> {
    replace(path, |sink| Ok(model.save(sink)?))
}

/// The model a run starts from: the job's checkpoint with its optimizer state
/// when resuming, the model's weights otherwise.
pub(crate) fn starting_point<O>(
    weights: &Path,
    job: &Path,
    resume: bool,
    load_optimizer: impl FnOnce(&MusicTransformer, BufReader<File>) -> Result<O>,
) -> Result<(MusicTransformer, Option<O>)> {
    if !resume {
        return Ok((load_model(weights)?, None));
    }
    let step = latest_step(job).context("This job has no checkpoint.")?;
    let model = load_model(&checkpoint_file(job, step))?;
    let state =
        File::open(optimizer_file(job, step)).context("Cannot open the optimizer state.")?;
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
/// `settings` is read before every step; `report` gets every status.
pub(crate) fn run(
    engine: &mut dyn TrainEngine,
    data: Data<'_>,
    job: &Path,
    settings: impl Fn() -> Option<Settings>,
    cancelled: impl Fn() -> bool + Sync,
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
        "checkpoint_step": null, "loss": null, "validation_loss": null,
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
        let end = train::train(
            engine,
            data,
            &mut || {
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
                        save_checkpoint(job, optimizer.step, model, |sink| {
                            Ok(train::save_optimizer(optimizer, model, sink)?)
                        })
                        .map_err(|e| format!("Could not save a checkpoint: {e:#}"))?;
                        set_field(
                            &mut progress.borrow_mut(),
                            "checkpoint_step",
                            json!(optimizer.step),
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
        );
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
    use crate::generator_architecture::GeneratorConfig;
    use hmmly_ml_audio::train::CpuTrainer;

    /// The smallest model the app accepts, trained on the CPU engine.
    #[test]
    fn trains_saves_resumes_and_cancels_a_job() {
        let job = std::env::temp_dir().join(format!("training-job-{}", std::process::id()));
        let _ = fs::remove_dir_all(&job);
        fs::create_dir_all(&job).unwrap();
        let config = GeneratorConfig {
            layers: 2,
            hidden_size: 128,
            attention_heads: 4,
            feed_forward_size: 128,
            context_frames: 32,
            chunk_frames: 8,
            memory_tokens: 2,
            ..GeneratorConfig::example()
        };
        // A model the app initialized, as a job finds it.
        crate::neural_artifact::initialize(&job, "tiny", config, 3).unwrap();
        let weights = job.join("models/tiny/model.safetensors");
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
                |state, status| states.borrow_mut().push((state.to_owned(), status)),
            )
            .unwrap()
        };
        let load = |model: &MusicTransformer, source| Ok(train::load_optimizer(model, source)?);

        assert!(!can_resume(&job));
        let (model, optimizer) = starting_point(&weights, &job, false, load).unwrap();
        let mut engine = CpuTrainer::new(model, optimizer).unwrap();
        let RunEnd::Completed {
            validation_loss: first,
        } = go(&mut engine, 1)
        else {
            panic!("cancelled")
        };
        assert!(can_resume(&job));
        assert!(states
            .borrow()
            .iter()
            .any(|(state, _)| state == "validating"));
        let last = states.borrow().last().unwrap().1.clone();
        assert_eq!(
            (last["step"].as_u64(), last["checkpoint_step"].as_u64()),
            (Some(1), Some(1))
        );
        // What training saves, the app still accepts.
        crate::neural_artifact::validate(&checkpoint_path(&job).unwrap(), Some("tiny")).unwrap();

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
        assert!(!checkpoint_file(&job, 1).exists() && !optimizer_file(&job, 1).exists());
        // Files of a step that was never named are not resumed from.
        fs::write(optimizer_file(&job, 4), b"half").unwrap();
        assert_eq!(latest_step(&job), Some(3));

        cancelled.store(true, Ordering::Release);
        assert_eq!(go(&mut engine, 1), RunEnd::Cancelled);
        assert_eq!(
            (states.borrow().last().unwrap().0.as_str(), engine.steps()),
            ("cancelled", 3)
        );
        let _ = fs::remove_dir_all(job);
    }
}
