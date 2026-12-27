//! The Spectral model's part of a training job: its step loop over the frames
//! the recordings were processed into.
use super::{remove_trained_sources, TrainingJob, TrainingSettings, PAUSE_POLL};
use crate::{claims, claims::Claim, frames, model_store};
use anyhow::{anyhow, Context, Result};
use fahrstuhlmusik_song::spectral::preprocessing;
use hmmly_ml_audio::spectral::{Frames, Model, Preprocessing};
use hmmly_ml_session::SessionError;
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
    thread,
    time::Instant,
};

/// The stored Spectral model and the preprocessing it learns from.
pub(super) fn stored(bytes: &[u8]) -> Result<(Model, Preprocessing)> {
    let model = Model::load(bytes)?;
    let fft_size = u32::try_from((model.bins() - 1) * 2)?;
    Ok((model, preprocessing(fft_size)?))
}

/// Frames of one recording that are learned in one step.
struct Batch {
    file: usize,
    start: u64,
    frames: u64,
}

/// Each recording in batches of at most `size` frames, none of a single one.
/// Where `size` is 2 and a recording's frames are odd in number, its last batch
/// takes a frame of the one before again.
fn batches(counts: &[u64], size: u64) -> Vec<Batch> {
    let mut batches = Vec::new();
    for (file, &count) in counts.iter().enumerate() {
        let parts = count.div_ceil(size).max(1);
        let mut end = 0;
        for part in 0..parts {
            let share = count / parts + u64::from(part < count % parts);
            end += share;
            let frames = share.max(2);
            batches.push(Batch {
                file,
                start: end - frames,
                frames,
            });
        }
    }
    batches
}

/// Store the model as its next version and drop the one before: a checkpoint is
/// no revision to keep.
fn keep(job: &TrainingJob, model: &Model) -> Result<u32> {
    let mut bytes = Vec::new();
    model.save(&mut bytes)?;
    let store = job.store.as_ref();
    let version = model_store::add_version(store, &job.model_id, &bytes)?;
    if version > 1 {
        match store.delete_version(&model_store::model_id(&job.model_id)?, version - 1) {
            Ok(()) | Err(SessionError::NotFound) => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(version)
}

impl TrainingJob {
    /// The frames file of every recording and how many frames it holds.
    fn frame_files(&self, preprocessing: &Preprocessing) -> Result<Vec<(PathBuf, u64)>> {
        let fft_size = preprocessing.fft_size;
        let frame_bytes = preprocessing.bins()? as u64 * 4;
        let total = self.manifest.items.len();
        let mut files = Vec::with_capacity(total);
        for item in &self.manifest.items {
            self.status(
                "preparing",
                json!({"items_done": files.len(), "items_total": total}),
            );
            if !frames::adopt(&self.root, &self.manifest.dataset_id, fft_size, item)? {
                return Err(anyhow!(
                    "Item '{}' is not processed for an FFT size of {fft_size}. Press Process on the Recordings tab.",
                    item.item_id
                ));
            }
            let path = frames::dataset_path(&self.root, &self.manifest.dataset_id, fft_size, item);
            let count = path.metadata()?.len() / frame_bytes;
            if count < 2 {
                return Err(anyhow!("Item '{}' is too short.", item.item_id));
            }
            files.push((path, count));
        }
        Ok(files)
    }

    /// The step a resumed job goes on from.
    fn position(&self) -> u64 {
        super::read_json(&self.directory.join("position.json"))
            .and_then(|position| position.get("step")?.as_u64())
            .unwrap_or(0)
    }

    pub(super) fn train_spectral(&self) -> Result<()> {
        let weights = model_store::read(self.store.as_ref(), &self.model_id)?
            .context("The model is no longer stored.")?;
        let (mut model, preprocessing) = stored(&weights)?;
        drop(weights);
        let files = self.frame_files(&preprocessing)?;
        let counts: Vec<u64> = files.iter().map(|(_, count)| *count).collect();
        let batches = batches(&counts, u64::from(self.settings.batch_size));
        let engine = self
            .spectral
            .on(self.backend, *self.cards.first().context("No card.")?)?;
        let frame_bytes = preprocessing.bins()? as u64 * 4;
        let per_epoch = batches.len() as u64;
        let first = if self.resume { self.position() } else { 0 };
        let started = Instant::now();
        let mut step = first;
        let mut saved = None;
        loop {
            // Read before every step, so that a change takes effect at once.
            let settings: TrainingSettings = self.settings_file().unwrap_or(self.settings.clone());
            let total = per_epoch * u64::from(settings.epochs);
            if step >= total || self.run.cancelled() {
                break;
            }
            let claim = |&card: &u32| claims::generating_on(&Claim::on(self.backend, card));
            if self.cards.iter().any(claim) {
                self.status("paused", json!({"step": step}));
                thread::sleep(PAUSE_POLL);
                continue;
            }
            let batch = batches
                .get(usize::try_from(step % per_epoch)?)
                .context("No batch.")?;
            let (path, _) = files.get(batch.file).context("No recording.")?;
            let mut file = File::open(path)?;
            file.seek(SeekFrom::Start(batch.start * frame_bytes))?;
            let mut bytes = vec![0; usize::try_from(batch.frames * frame_bytes)?];
            file.read_exact(&mut bytes)?;
            let frames = Frames::from_le_bytes(&bytes, &preprocessing)?;
            engine
                .train(&mut model, &frames)
                .context("Spectral training failed.")?;
            step += 1;
            let due = step % u64::from(settings.checkpoint_every) == 0 || step == total;
            if due {
                saved = Some(keep(self, &model)?);
                super::write_json(
                    &self.directory.join("position.json"),
                    &json!({"step": step}),
                )?;
            }
            let elapsed = started.elapsed().as_secs_f64();
            let pace = elapsed / (step - first) as f64;
            self.status(
                "running",
                json!({
                    "step": step, "completed_chunks": step, "total_chunks": total,
                    "chunks_per_epoch": per_epoch, "epoch": (step - 1) / per_epoch + 1,
                    "elapsed_seconds": elapsed, "step_seconds": pace,
                    "eta_seconds": pace * (total - step) as f64,
                }),
            );
        }
        if self.run.cancelled() {
            return Ok(());
        }
        let version = match saved {
            Some(version) => version,
            None => keep(self, &model)?,
        };
        let cleanup = match remove_trained_sources(&self.dataset_lock, &self.root, &self.manifest) {
            Ok(removed) => json!({"completed": true, "removed_objects": removed}),
            Err(error) => json!({"completed": false, "error": format!("{error:#}")}),
        };
        let outcome: Value = json!({
            "step": step, "completed_chunks": step, "total_chunks": step,
            "model_version": version, "source_audio_cleanup": cleanup,
        });
        self.status("running", outcome);
        self.run.complete()
    }
}

#[cfg(test)]
mod tests {
    use super::batches;

    #[test]
    fn batches_cover_every_frame_within_the_chosen_size() {
        let cut: Vec<_> = batches(&[3, 10, 2], 4)
            .iter()
            .map(|b| (b.file, b.start, b.frames))
            .collect();
        assert_eq!(cut, [(0, 0, 3), (1, 0, 4), (1, 4, 3), (1, 7, 3), (2, 0, 2)]);
        for size in 2..9 {
            for count in 2..40 {
                let mut covered = 0;
                for batch in batches(&[count], size) {
                    assert!((2..=size).contains(&batch.frames), "{count} by {size}");
                    assert!(batch.start <= covered);
                    covered = batch.start + batch.frames;
                }
                assert_eq!(covered, count);
            }
        }
    }
}
