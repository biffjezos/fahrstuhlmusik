//! A training job, whatever the model: one route starts it, and the stored
//! model decides which step loop it runs, beside each other in this folder.
use crate::{
    auth::Seen,
    claims::{self, Claim, Lease},
    compute::{self, Backend},
    dataset_ingest,
    files::replace,
    http::{api_error, cancel_job, invalid_id, job_status, ApiJson},
    jobs::{self, Run},
    model_store,
    model_store::safe_id,
    training::Checkpoints,
    AppState,
};
use anyhow::{anyhow, Context, Result};
use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use hmmly_dataset::DatasetManifest;
use hmmly_ml_session::{ArtifactStore, SessionError};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::{Path as FsPath, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::sync::RwLock;

mod spectral;
mod transformer;

/// How often a running job's idle limit is looked at.
const IDLE_POLL: Duration = Duration::from_secs(5);
/// How often a paused step loop looks again.
const PAUSE_POLL: Duration = Duration::from_millis(250);

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/models/train", post(start_training))
        .route(
            "/models/training-jobs/{job_id}",
            get(training_status).post(cancel_training),
        )
        .route(
            "/models/training-jobs/{job_id}/settings",
            post(update_training_settings),
        )
}

fn write_json(path: &FsPath, value: &impl Serialize) -> Result<()> {
    let bytes = serde_json::to_vec(value)?;
    replace(path, |out| Ok(out.write_all(&bytes)?))
}

fn read_json(path: &FsPath) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// Training settings that may also change while a job runs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
struct TrainingSettings {
    /// Spectral frames learned in one step.
    batch_size: u32,
    epochs: u32,
    learning_rate: f64,
    checkpoint_every: u32,
    /// Stop the job after this many minutes without a request from a client;
    /// 0 keeps training.
    idle_stop_minutes: u32,
}

impl Default for TrainingSettings {
    fn default() -> Self {
        Self {
            batch_size: 128,
            epochs: 1,
            learning_rate: 1e-4,
            checkpoint_every: 200,
            idle_stop_minutes: 0,
        }
    }
}

impl TrainingSettings {
    fn validate(&self) -> Result<()> {
        if !(2..=50_000).contains(&self.batch_size)
            || !(1..=100).contains(&self.epochs)
            || !(1e-7..=1e-2).contains(&self.learning_rate)
            || !(1..=100_000).contains(&self.checkpoint_every)
        {
            return Err(anyhow!("Allowed: batch size 2-50000, epochs 1-100, learning rate 1e-7 to 1e-2, checkpoint every 1-100000 steps."));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct TrainingRequest {
    model_id: String,
    dataset_id: String,
    /// What trains. Several CUDA cards each compute one chunk of a step.
    backend: Backend,
    cards: Vec<u32>,
    #[serde(default)]
    resume: bool,
    #[serde(default)]
    job_id: Option<String>,
    #[serde(flatten)]
    settings: TrainingSettings,
}

/// Which step loop a model takes.
#[derive(Clone, Copy)]
enum Trainer {
    Transformer,
    Spectral,
}

struct TrainingJob {
    root: PathBuf,
    directory: PathBuf,
    job_id: String,
    model_id: String,
    manifest: DatasetManifest,
    resume: bool,
    settings: TrainingSettings,
    backend: Backend,
    cards: Vec<u32>,
    dataset_lock: Arc<RwLock<()>>,
    store: Arc<dyn ArtifactStore>,
    spectral: Arc<compute::SpectralEngines>,
    run: Run,
}

impl TrainingJob {
    /// Everything a status says, as of now.
    fn record(&self, state: &str, extra: Value) -> Value {
        let mut status = json!({
            "state": state, "job_id": self.job_id, "model_id": self.model_id,
            "dataset_id": self.manifest.dataset_id, "settings": self.settings,
            "backend": self.backend, "cards": self.cards,
        });
        if let (Some(target), Value::Object(extra)) = (status.as_object_mut(), extra) {
            target.extend(extra);
        }
        status
    }

    fn status(&self, state: &str, extra: Value) {
        let status = self.record(state, extra);
        let step = status.get("step").and_then(Value::as_u64).unwrap_or(0);
        if let Err(error) = self.run.report(step, status) {
            eprintln!("Cannot record the training status: {error:#}");
        }
    }

    fn settings_file(&self) -> Option<TrainingSettings> {
        serde_json::from_value(read_json(&self.directory.join("settings.json"))?).ok()
    }

    fn work(&self, trainer: Trainer) {
        let result = self.run.begin().and_then(|()| match trainer {
            Trainer::Spectral => self.train_spectral(),
            Trainer::Transformer => {
                let prepared = self.prepare()?;
                if self.run.cancelled() {
                    return Ok(());
                }
                self.train(&prepared)
            }
        });
        match result {
            Err(error) if !self.run.cancelled() => {
                let failed = self.record("failed", json!({"error": format!("{error:#}")}));
                if let Err(error) = self.run.fail(failed) {
                    eprintln!("Cannot record the training failure: {error:#}");
                }
            }
            _ => {}
        }
    }
}

/// Why a job was stopped by the server itself, beside its settings.
const STOPPED: &str = "stopped.json";

/// Stops the job as the Stop button does once no client was heard from for as
/// long as its settings say, so that it can be resumed. Ends with the job.
fn watch_idle(jobs: &jobs::Jobs, seen: &Seen, job_id: &str, directory: &FsPath) {
    loop {
        std::thread::sleep(IDLE_POLL);
        if !matches!(jobs.active(jobs::Kind::Training, job_id), Ok(true)) {
            return;
        }
        let minutes = read_json(&directory.join("settings.json"))
            .and_then(|value| serde_json::from_value::<TrainingSettings>(value).ok())
            .map_or(0, |settings| settings.idle_stop_minutes);
        if idle_too_long(seen.idle(), minutes) {
            let reason = json!(format!("stopped after {minutes} min without a connection"));
            if let Err(error) = write_json(&directory.join(STOPPED), &reason) {
                eprintln!("Cannot record why training stopped: {error:#}");
            }
            if let Err(error) = jobs.cancel(jobs::Kind::Training, job_id) {
                eprintln!("Cannot stop the idle training job: {error:#}");
            }
            return;
        }
    }
}

fn idle_too_long(idle: Duration, minutes: u32) -> bool {
    minutes > 0 && idle >= Duration::from_secs(u64::from(minutes) * 60)
}

/// Remove the source audio a job trained on, while nothing uploads or reuses
/// audio. Blocks, so not for an async context.
fn remove_trained_sources(
    lock: &RwLock<()>,
    root: &FsPath,
    manifest: &DatasetManifest,
) -> Result<usize> {
    let _exclusive = lock.blocking_write();
    dataset_ingest::remove_unshared_sources(root, manifest)
}

async fn start_training(
    State(s): State<AppState>,
    ApiJson(request): ApiJson<TrainingRequest>,
) -> Response {
    let chosen = match compute::chosen(compute::offers(), request.backend, &request.cards) {
        Ok(chosen) => chosen,
        Err(message) => return compute::invalid(message),
    };
    // Until the job holds its claims, which from then on keep the dataset.
    let _guard = s.dataset_lock.clone().read_owned().await;
    if let Err(error) = request.settings.validate() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_TRAINING_CONFIG",
            error.to_string(),
        );
    }
    let job_id = request
        .job_id
        .filter(|id| !id.is_empty())
        .unwrap_or_else(|| jobs::new_id("job"));
    if !safe_id(&job_id) || !safe_id(&request.model_id) {
        return invalid_id();
    }
    let manifest = match dataset_ingest::load_manifest(&s.dataset_dir, &request.dataset_id).await {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "DATASET_MANIFEST_NOT_FOUND",
                format!("{error:#}"),
            )
        }
    };
    if let Err(error) = manifest.validate_for_training() {
        return api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "DATASET_NOT_READY_FOR_TRAINING",
            error.to_string(),
        );
    }
    if job_id.len() > jobs::MAX_NAME_BYTES {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_ID",
            format!("A job ID has at most {} characters.", jobs::MAX_NAME_BYTES),
        );
    }
    let directory = s.dataset_dir.join("training-jobs").join(&job_id);
    if model_store::model_id(&request.model_id).is_err() {
        return invalid_id();
    }
    // Held to the end of the job: it writes the model, its own folder and the
    // dataset's tokens, and removes the dataset's source audio.
    let backend = request.backend;
    let cards = request.cards.iter();
    let claims = cards.map(|&card| Claim::on(backend, card)).chain([
        Claim::Model(request.model_id.clone()),
        Claim::Job(directory.clone()),
        Claim::Dataset(manifest.dataset_id.clone()),
    ]);
    let lease = match Lease::acquire(claims) {
        Ok(lease) => lease,
        Err(taken) => return claims::busy_response(taken),
    };
    let store = s.jobs.artifacts();
    let (models, name) = (store.clone(), request.model_id.clone());
    let checked = tokio::task::spawn_blocking(move || {
        let weights = model_store::read(models.as_ref(), &name)?.context("No such model.")?;
        if spectral::stored(&weights).is_ok() {
            if chosen.len() != 1 {
                return Err(anyhow!("The Spectral model trains on one device."));
            }
            return Ok(Trainer::Spectral);
        }
        transformer::check(&weights, &chosen)?;
        Ok(Trainer::Transformer)
    })
    .await;
    let trainer = match checked {
        Ok(Ok(trainer)) => trainer,
        Ok(Err(error)) => {
            return api_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "MODEL_NOT_TRAINABLE",
                format!("{error:#}"),
            )
        }
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "TRAINING_CHECK_FAILED",
                format!("{error:#}"),
            )
        }
    };
    if directory.exists() && !request.resume {
        return api_error(
            StatusCode::CONFLICT,
            "TRAINING_JOB_EXISTS",
            "Tick resume to continue this job, or leave the job ID empty.",
        );
    }
    let checkpoints = Checkpoints {
        store: store.as_ref(),
        job: &job_id,
    };
    let resumable = match trainer {
        Trainer::Transformer => matches!(checkpoints.can_resume(), Ok(true)),
        Trainer::Spectral => directory.join("position.json").is_file(),
    };
    if request.resume && !resumable {
        return api_error(
            StatusCode::CONFLICT,
            "TRAINING_CHECKPOINT_NOT_FOUND",
            "No checkpoint exists for this job ID.",
        );
    }
    let prepared = fs::create_dir_all(&directory)
        .map_err(anyhow::Error::from)
        .and_then(|()| write_json(&directory.join("settings.json"), &request.settings))
        .and_then(|()| {
            let queued = json!({
                "job_id": job_id, "model_id": request.model_id,
                "dataset_id": manifest.dataset_id, "settings": request.settings,
                "backend": request.backend, "cards": request.cards,
            });
            s.jobs.start(jobs::Kind::Training, &job_id, queued)
        });
    let run = match prepared {
        Ok(run) => run,
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "TRAINING_JOB_CREATE_FAILED",
                format!("{error:#}"),
            )
        }
    };
    let job = TrainingJob {
        root: s.dataset_dir.clone(),
        directory,
        job_id: job_id.clone(),
        model_id: request.model_id,
        manifest,
        resume: request.resume,
        settings: request.settings,
        backend: request.backend,
        cards: request.cards,
        dataset_lock: s.dataset_lock.clone(),
        store,
        spectral: s.spectral_engines.clone(),
        run,
    };
    // An earlier stop of this job says nothing about this run.
    let _ = fs::remove_file(job.directory.join(STOPPED));
    let (jobs, seen, id, folder) = (
        s.jobs.clone(),
        s.seen.clone(),
        job_id.clone(),
        job.directory.clone(),
    );
    std::thread::spawn(move || watch_idle(&jobs, &seen, &id, &folder));
    tokio::task::spawn_blocking(move || {
        let _lease = lease;
        job.work(trainer);
    });
    (
        StatusCode::ACCEPTED,
        Json(json!({"job_id": job_id, "state": "queued"})),
    )
        .into_response()
}

fn training_dir(state: &AppState, job_id: &str) -> Option<PathBuf> {
    safe_id(job_id).then(|| state.dataset_dir.join("training-jobs").join(job_id))
}

async fn training_status(State(s): State<AppState>, Path(job_id): Path<String>) -> Response {
    if !safe_id(&job_id) {
        return invalid_id();
    }
    let stopped = training_dir(&s, &job_id).and_then(|folder| read_json(&folder.join(STOPPED)));
    match (stopped, s.jobs.status(jobs::Kind::Training, &job_id)) {
        (Some(reason), Ok(Some(mut status)))
            if status.get("state").and_then(Value::as_str) == Some("cancelled") =>
        {
            if let Some(fields) = status.as_object_mut() {
                fields.insert("reason".to_owned(), reason);
            }
            Json(status).into_response()
        }
        _ => job_status(&s.jobs, jobs::Kind::Training, &job_id),
    }
}

async fn cancel_training(State(s): State<AppState>, Path(job_id): Path<String>) -> Response {
    if !safe_id(&job_id) {
        return invalid_id();
    }
    cancel_job(&s.jobs, jobs::Kind::Training, &job_id)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SettingsUpdate {
    epochs: Option<u32>,
    learning_rate: Option<f64>,
    checkpoint_every: Option<u32>,
    idle_stop_minutes: Option<u32>,
}

impl SettingsUpdate {
    fn apply(&self, settings: &mut TrainingSettings) {
        if let Some(value) = self.epochs {
            settings.epochs = value;
        }
        if let Some(value) = self.learning_rate {
            settings.learning_rate = value;
        }
        if let Some(value) = self.checkpoint_every {
            settings.checkpoint_every = value;
        }
        if let Some(value) = self.idle_stop_minutes {
            settings.idle_stop_minutes = value;
        }
    }
}

async fn update_training_settings(
    State(s): State<AppState>,
    Path(job_id): Path<String>,
    ApiJson(update): ApiJson<SettingsUpdate>,
) -> Response {
    let Some(directory) = training_dir(&s, &job_id) else {
        return invalid_id();
    };
    let path = directory.join("settings.json");
    let Some(mut settings) =
        read_json(&path).and_then(|v| serde_json::from_value::<TrainingSettings>(v).ok())
    else {
        return api_error(
            StatusCode::NOT_FOUND,
            "TRAINING_JOB_NOT_FOUND",
            "Training job does not exist.",
        );
    };
    update.apply(&mut settings);
    if let Err(error) = settings.validate() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_TRAINING_CONFIG",
            error.to_string(),
        );
    }
    match write_json(&path, &settings) {
        Ok(()) => Json(settings).into_response(),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "SETTINGS_STORE_FAILED",
            format!("{error:#}"),
        ),
    }
}

/// Store `bytes` as the model's next version and drop the one before: a
/// checkpoint is no revision to keep.
fn keep(store: &dyn ArtifactStore, model_id: &str, bytes: &[u8]) -> Result<u32> {
    let version = model_store::add_version(store, model_id, bytes)?;
    if version > 1 {
        match store.delete_version(&model_store::model_id(model_id)?, version - 1) {
            Ok(()) | Err(SessionError::NotFound) => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(version)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_stop_is_off_at_zero_and_counts_whole_minutes() {
        assert!(!idle_too_long(Duration::from_secs(u64::MAX / 2), 0));
        assert!(!idle_too_long(Duration::from_secs(119), 2));
        assert!(idle_too_long(Duration::from_secs(120), 2));
        assert_eq!(TrainingSettings::default().idle_stop_minutes, 0);
    }

    #[test]
    fn settings_change_only_what_is_sent_and_stay_in_range() {
        let mut settings = TrainingSettings::default();
        let update: SettingsUpdate =
            serde_json::from_value(json!({"checkpoint_every": 25})).unwrap();
        update.apply(&mut settings);
        assert_eq!(
            settings,
            TrainingSettings {
                checkpoint_every: 25,
                ..TrainingSettings::default()
            }
        );
        assert!(settings.validate().is_ok());
        settings.checkpoint_every = 0;
        assert!(settings.validate().is_err());
        assert!(serde_json::from_value::<SettingsUpdate>(json!({"hidden_size": 2})).is_err());
        let request: TrainingRequest = serde_json::from_value(
            json!({"model_id": "m", "dataset_id": "d", "backend": "cuda", "cards": [0],
                "checkpoint_every": 5}),
        )
        .unwrap();
        assert_eq!(
            (request.settings.checkpoint_every, request.settings.epochs),
            (5, 1)
        );
        // No backend is assumed.
        assert!(serde_json::from_value::<TrainingRequest>(
            json!({"model_id": "m", "dataset_id": "d", "cards": [0]})
        )
        .is_err());
    }

    #[test]
    fn trained_audio_is_not_removed_while_an_upload_uses_it() {
        let root = std::env::temp_dir().join(format!("cleanup-lock-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let digest = "a".repeat(64);
        let manifest: DatasetManifest = serde_json::from_value(json!({
            "manifest_version": 1, "dataset_id": "d", "description": "test", "items": [{
                "item_id": "item-0", "audio_path": "item-0.wav", "audio_sha256": digest,
                "split": "train", "sample_rate": 8000, "channels": 1, "duration_ms": 1,
                "provenance": "test", "rights_basis": "test",
            }],
        }))
        .unwrap();
        fs::create_dir_all(root.join("manifests")).unwrap();
        fs::create_dir_all(root.join("objects/aa")).unwrap();
        write_json(&root.join("manifests/d.json"), &manifest).unwrap();
        let object = root.join("objects/aa").join(&digest);
        fs::write(&object, b"x").unwrap();

        let lock = RwLock::new(());
        std::thread::scope(|scope| {
            // An upload that is under way.
            let uploading = lock.blocking_read();
            let removal = scope.spawn(|| remove_trained_sources(&lock, &root, &manifest));
            std::thread::sleep(std::time::Duration::from_millis(200));
            assert!(object.exists() && !removal.is_finished());
            drop(uploading);
            assert_eq!(removal.join().unwrap().unwrap(), 1);
        });
        assert!(!object.exists());
        fs::remove_dir_all(root).unwrap();
    }
}
