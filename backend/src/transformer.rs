//! Transformer model jobs: initialization and training. Training runs on the GPU
//! with hmmly-ml; one job owns the GPU at a time.
use crate::{
    capabilities::{self, Work},
    codec_runtime, codec_training_data, dataset_ingest,
    dataset_manifest::DatasetManifest,
    generator_architecture::GeneratorConfig,
    http::{api_error, require_token},
    model_store,
    neural_artifact::{self, safe_id},
    training, AppState,
};
use anyhow::{anyhow, Context, Result};
use axum::{
    body::Body,
    extract::{rejection::JsonRejection, Path, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use hmmly_compute_cuda::CudaRuntime;
use hmmly_ml_audio::train::{self, Data, RunEnd, TrainEngine};
use hmmly_ml_audio_cuda::{CudaTrainer, Matmul};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path as FsPath, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

static GPU_BUSY: AtomicBool = AtomicBool::new(false);
static JOB_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Held by whatever is using the GPU; one holder at a time.
pub(crate) struct GpuLease;
impl GpuLease {
    pub(crate) fn acquire() -> Option<Self> {
        GPU_BUSY
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self)
    }
}
impl Drop for GpuLease {
    fn drop(&mut self) {
        GPU_BUSY.store(false, Ordering::Release);
    }
}

/// The lease is one per process, so tests that take it run one at a time.
#[cfg(test)]
pub(crate) static GPU_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub fn gpu_busy() -> bool {
    GPU_BUSY.load(Ordering::Acquire)
}

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/capabilities", get(capabilities_report))
        .route("/models/transformer/initialize", post(initialize))
        .route("/models/transformer/train", post(start_training))
        .route(
            "/models/transformer/training-jobs/{job_id}",
            get(training_status).post(cancel_training),
        )
        .route(
            "/models/transformer/training-jobs/{job_id}/settings",
            post(update_training_settings),
        )
        .route(
            "/models/transformer/training-jobs/{job_id}/checkpoint",
            get(download_checkpoint),
        )
}

macro_rules! json_body {
    ($payload:expr) => {
        match $payload {
            Ok(Json(value)) => value,
            Err(error) => {
                return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", format!("{error}"))
            }
        }
    };
}

pub(crate) fn invalid_id() -> Response {
    api_error(
        StatusCode::BAD_REQUEST,
        "INVALID_ID",
        "IDs use letters, digits, '-' and '_' only.",
    )
}

pub(crate) fn gpu_busy_response() -> Response {
    api_error(
        StatusCode::CONFLICT,
        "GPU_BUSY",
        "The GPU is busy with another training job. Cancel it or wait.",
    )
}

pub(crate) fn new_id(prefix: &str) -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!(
        "{prefix}-{now}-{}",
        JOB_COUNTER.fetch_add(1, Ordering::Relaxed)
    )
}

pub(crate) fn write_json(path: &FsPath, value: &impl Serialize) -> Result<()> {
    let temporary = path.with_extension(format!(
        "tmp{}",
        JOB_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&temporary, serde_json::to_vec(value)?)?;
    fs::rename(&temporary, path)?;
    Ok(())
}

fn read_json(path: &FsPath) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// A status file that still says a job is active although nothing owns the GPU
/// was left behind by a server restart.
pub(crate) fn job_status(directory: &FsPath) -> Option<Value> {
    let mut status = read_json(&directory.join("status.json"))?;
    let active = matches!(
        status.get("state").and_then(Value::as_str),
        Some("queued" | "preparing" | "running" | "validating" | "checkpointing")
    );
    if active && !gpu_busy() {
        training::set_field(&mut status, "state", json!("interrupted"));
    }
    Some(status)
}

pub(crate) async fn file_response(path: PathBuf, content_type: &'static str) -> Response {
    match tokio::fs::read(&path).await {
        Ok(bytes) => {
            let mut response = Response::new(Body::from(bytes));
            let headers = response.headers_mut();
            headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            response
        }
        Err(_) => api_error(
            StatusCode::NOT_FOUND,
            "FILE_NOT_FOUND",
            "That file does not exist (yet).",
        ),
    }
}

async fn capabilities_report(State(s): State<AppState>, headers: HeaderMap) -> Response {
    require_token!(s, headers);
    match tokio::task::spawn_blocking(capabilities::report).await {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(error)) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "CAPABILITIES_FAILED",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "CAPABILITIES_FAILED",
            format!("{error:#}"),
        ),
    }
}

#[derive(Deserialize)]
struct InitializeRequest {
    model_id: String,
    seed: u64,
    #[serde(default)]
    preset: Option<String>,
    #[serde(default)]
    config: Option<GeneratorConfig>,
}

async fn initialize(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<InitializeRequest>, JsonRejection>,
) -> Response {
    require_token!(s, headers);
    let request = json_body!(payload);
    match model_store::folder(&s.dataset_dir, &request.model_id) {
        Ok(folder) if folder.exists() => {
            return api_error(
                StatusCode::CONFLICT,
                "MODEL_EXISTS",
                "A model with this name already exists. Delete it first or choose another name.",
            )
        }
        Ok(_) => {}
        Err(_) => return invalid_id(),
    }
    let config = match (request.config, request.preset.as_deref()) {
        (Some(config), None) => Ok(config),
        (None, preset) => GeneratorConfig::preset(preset.unwrap_or("base")),
        (Some(_), Some(_)) => Err(anyhow!("Send either a preset or a config, not both.")),
    };
    let root = s.dataset_dir.clone();
    let result = tokio::task::spawn_blocking(move || {
        let config = config?;
        config.validate()?;
        capabilities::check_fits(capabilities::detect_gpu().as_ref(), &config, Work::Train)?;
        neural_artifact::initialize(&root, &request.model_id, config, request.seed)
    })
    .await;
    match result {
        Ok(Ok(receipt)) => (StatusCode::CREATED, Json(receipt)).into_response(),
        Ok(Err(error)) => api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "TRANSFORMER_INITIALIZATION_FAILED",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "TRANSFORMER_INITIALIZATION_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

/// Training settings that may also change while a job runs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
struct TrainingSettings {
    epochs: u32,
    learning_rate: f64,
    checkpoint_every: u32,
}

impl Default for TrainingSettings {
    fn default() -> Self {
        Self {
            epochs: 1,
            learning_rate: 1e-4,
            checkpoint_every: 200,
        }
    }
}

impl TrainingSettings {
    fn validate(&self) -> Result<()> {
        if !(1..=100).contains(&self.epochs)
            || !(1e-7..=1e-2).contains(&self.learning_rate)
            || !(1..=100_000).contains(&self.checkpoint_every)
        {
            return Err(anyhow!("Allowed: epochs 1-100, learning rate 1e-7 to 1e-2, checkpoint every 1-100000 steps."));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct TrainingRequest {
    model_id: String,
    dataset_id: String,
    #[serde(default)]
    resume: bool,
    #[serde(default)]
    job_id: Option<String>,
    #[serde(flatten)]
    settings: TrainingSettings,
}

struct TrainingJob {
    root: PathBuf,
    directory: PathBuf,
    job_id: String,
    model_id: String,
    manifest: DatasetManifest,
    resume: bool,
    settings: TrainingSettings,
}

impl TrainingJob {
    fn model_dir(&self) -> Result<PathBuf> {
        model_store::folder(&self.root, &self.model_id)
    }

    fn model_file(&self) -> Result<PathBuf> {
        model_store::file(&self.root, &self.model_id)
    }

    fn status(&self, state: &str, extra: Value) {
        let mut status = json!({
            "state": state, "job_id": self.job_id, "model_id": self.model_id,
            "dataset_id": self.manifest.dataset_id, "settings": self.settings,
        });
        if let (Some(target), Value::Object(extra)) = (status.as_object_mut(), extra) {
            target.extend(extra);
        }
        let _ = write_json(&self.directory.join("status.json"), &status);
    }

    fn cancelled(&self) -> bool {
        self.directory.join("cancel").exists()
    }

    /// Tokenize new items and pack the examples for the current manifest.
    fn prepare(&self) -> Result<Vec<codec_training_data::TrainingExample>> {
        let total = self.manifest.items.len();
        let items = codec_runtime::tokenize_dataset(&self.root, &self.manifest, |done| {
            self.status(
                "preparing",
                json!({"items_done": done, "items_total": total}),
            );
            !self.cancelled()
        })?;
        let request = codec_training_data::PrepareRequest { items };
        Ok(codec_training_data::prepare(&self.root, &self.manifest, request)?.examples)
    }

    /// The settings as they are on disk now.
    fn settings_now(&self) -> Option<train::Settings> {
        let settings: TrainingSettings =
            serde_json::from_value(read_json(&self.directory.join("settings.json"))?).ok()?;
        Some(train::Settings {
            epochs: settings.epochs,
            learning_rate: settings.learning_rate as f32,
            checkpoint_every: settings.checkpoint_every,
        })
    }

    fn train(&self, prepared: &[codec_training_data::TrainingExample]) -> Result<()> {
        let train_split = training::examples(prepared, "train")?;
        let validation = training::examples(prepared, "validation")?;
        let (mut model, optimizer) = training::starting_point(
            &self.model_file()?,
            &self.directory,
            self.resume,
            |model, source| Ok(train::load_optimizer(model, source)?),
        )?;
        if model.model_id() != self.model_id {
            return Err(anyhow!(
                "The checkpoint of this job belongs to the model '{}'.",
                model.model_id()
            ));
        }
        model.set_decode_scale(training::decode_scale(prepared))?;
        let runtime = CudaRuntime::new(0).context("Cannot use the GPU.")?;
        let matmul = Matmul::best(&runtime)?;
        let mut engine = CudaTrainer::with_matmul(&runtime, model, optimizer, matmul)?;
        let end = training::run(
            &mut engine,
            Data {
                train: &train_split,
                validation: &validation,
            },
            &self.directory,
            || self.settings_now(),
            |state, mut progress| {
                training::set_field(&mut progress, "matmul", json!(matmul.name()));
                self.status(state, progress)
            },
        )?;
        match end {
            RunEnd::Cancelled => Ok(()),
            RunEnd::Completed { validation_loss } => {
                let steps = engine.steps();
                self.publish(
                    engine.snapshot()?.0,
                    json!({"completed_steps": steps, "validation_loss": validation_loss}),
                )
            }
        }
    }

    /// Publish the finished weights as a revision and as the model's latest.
    fn publish(
        &self,
        model: &hmmly_ml_audio::artifact::MusicTransformer,
        mut outcome: Value,
    ) -> Result<()> {
        let revision = self.model_dir()?.join("revisions").join(&self.job_id);
        fs::create_dir_all(&revision)?;
        let destination = revision.join("model.safetensors");
        let latest = self.model_file()?;
        let pending = latest.with_extension("safetensors.pending");
        training::save_model(model, &destination)?;
        neural_artifact::validate(&destination, Some(&self.model_id))?;
        fs::copy(&destination, &pending)?;
        fs::rename(&pending, &latest)?;
        model_store::mark_trained(&self.root, &self.model_id)?;
        let cleanup = match dataset_ingest::cleanup_trained_dataset_sources(
            &self.root,
            &self.manifest.dataset_id,
        ) {
            Ok(removed) => json!({"completed": true, "removed_objects": removed}),
            Err(error) => json!({"completed": false, "error": format!("{error:#}")}),
        };
        training::set_field(&mut outcome, "source_audio_cleanup", cleanup);
        self.status("completed", outcome);
        Ok(())
    }

    fn run(&self) {
        let result = self.prepare().and_then(|prepared| {
            if self.cancelled() {
                return Ok(());
            }
            self.train(&prepared)
        });
        if self.cancelled() && self.read_state().as_deref() != Some("cancelled") {
            self.status("cancelled", json!({}));
        } else if let Err(error) = result {
            self.status("failed", json!({"error": format!("{error:#}")}));
        }
    }

    fn read_state(&self) -> Option<String> {
        read_json(&self.directory.join("status.json"))?
            .get("state")?
            .as_str()
            .map(str::to_owned)
    }
}

async fn start_training(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<TrainingRequest>, JsonRejection>,
) -> Response {
    require_token!(s, headers);
    let request = json_body!(payload);
    let guard = s.dataset_lock.clone().read_owned().await;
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
        .unwrap_or_else(|| new_id("job"));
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
    let Some(lease) = GpuLease::acquire() else {
        return gpu_busy_response();
    };
    let job = TrainingJob {
        root: s.dataset_dir.clone(),
        directory: s.dataset_dir.join("training-jobs").join(&job_id),
        job_id: job_id.clone(),
        model_id: request.model_id,
        manifest,
        resume: request.resume,
        settings: request.settings,
    };
    let artifact = match job.model_file() {
        Ok(path) => path,
        Err(_) => return invalid_id(),
    };
    let checked = tokio::task::spawn_blocking(move || {
        let manifest = neural_artifact::validate(&artifact, None)?;
        // Examples are whole chunks with their start token.
        let chunk = codec_training_data::FRAMES_PER_CHUNK as u64;
        if u64::from(manifest.config.chunk_frames) < chunk || u64::from(manifest.config.context_frames) <= chunk {
            return Err(anyhow!("Training needs chunk_frames of at least {chunk} and more context_frames than that."));
        }
        capabilities::check_fits(capabilities::detect_gpu().as_ref(), &manifest.config, Work::Train)
    }).await;
    match checked {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            return api_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "TRANSFORMER_MODEL_NOT_TRAINABLE",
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
    }
    if job.directory.exists() && !job.resume {
        return api_error(
            StatusCode::CONFLICT,
            "TRAINING_JOB_EXISTS",
            "Tick resume to continue this job, or leave the job ID empty.",
        );
    }
    if job.resume && !training::can_resume(&job.directory) {
        return api_error(
            StatusCode::CONFLICT,
            "TRAINING_CHECKPOINT_NOT_FOUND",
            "No checkpoint exists for this job ID.",
        );
    }
    let _ = fs::remove_file(job.directory.join("cancel"));
    if let Err(error) = fs::create_dir_all(&job.directory)
        .map_err(anyhow::Error::from)
        .and_then(|()| write_json(&job.directory.join("settings.json"), &job.settings))
    {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "TRAINING_JOB_CREATE_FAILED",
            format!("{error:#}"),
        );
    }
    job.status("queued", json!({}));
    tokio::task::spawn_blocking(move || {
        let _lease = lease;
        // Preparation reads the dataset; the GPU lease covers it from then on.
        let _guard = guard;
        job.run();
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

async fn training_status(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(job_id): Path<String>,
) -> Response {
    require_token!(s, headers);
    let Some(directory) = training_dir(&s, &job_id) else {
        return invalid_id();
    };
    match job_status(&directory) {
        Some(status) => Json(status).into_response(),
        None => api_error(
            StatusCode::NOT_FOUND,
            "TRAINING_JOB_NOT_FOUND",
            "Training job does not exist.",
        ),
    }
}

pub(crate) fn request_cancel(directory: &FsPath) -> Response {
    let Some(status) = job_status(directory) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "JOB_NOT_FOUND",
            "Job does not exist.",
        );
    };
    if matches!(
        status.get("state").and_then(Value::as_str),
        Some("completed" | "failed" | "cancelled" | "interrupted")
    ) {
        return api_error(
            StatusCode::CONFLICT,
            "JOB_NOT_ACTIVE",
            "The job has already ended.",
        );
    }
    match fs::write(directory.join("cancel"), b"cancel") {
        Ok(()) => Json(json!({"cancel_requested": true})).into_response(),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "CANCEL_FAILED",
            error.to_string(),
        ),
    }
}

async fn cancel_training(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(job_id): Path<String>,
) -> Response {
    require_token!(s, headers);
    let Some(directory) = training_dir(&s, &job_id) else {
        return invalid_id();
    };
    request_cancel(&directory)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SettingsUpdate {
    epochs: Option<u32>,
    learning_rate: Option<f64>,
    checkpoint_every: Option<u32>,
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
    }
}

async fn update_training_settings(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(job_id): Path<String>,
    payload: std::result::Result<Json<SettingsUpdate>, JsonRejection>,
) -> Response {
    require_token!(s, headers);
    let update = json_body!(payload);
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

async fn download_checkpoint(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(job_id): Path<String>,
) -> Response {
    require_token!(s, headers);
    let Some(directory) = training_dir(&s, &job_id) else {
        return invalid_id();
    };
    let Some(path) = training::checkpoint_path(&directory) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "CHECKPOINT_NOT_FOUND",
            "This job has no checkpoint yet.",
        );
    };
    file_response(path, "application/octet-stream").await
}

#[cfg(test)]
mod tests {
    use super::*;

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
            json!({"model_id": "m", "dataset_id": "d", "checkpoint_every": 5}),
        )
        .unwrap();
        assert_eq!(
            (request.settings.checkpoint_every, request.settings.epochs),
            (5, 1)
        );
    }

    #[test]
    fn only_one_job_owns_the_gpu() {
        let _serial = GPU_TESTS.lock().unwrap();
        let lease = GpuLease::acquire().unwrap();
        assert!(GpuLease::acquire().is_none() && gpu_busy());
        drop(lease);
        assert!(!gpu_busy());
    }
}
