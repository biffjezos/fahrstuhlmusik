//! Transformer model jobs: initialization and training. Training runs on the GPU
//! with hmmly-ml; one job owns the GPU at a time.
use crate::{
    capabilities::{self, Work},
    claims::{self, Claim, Lease},
    codec_runtime, codec_training_data,
    compute::{self, Backend, Device},
    dataset_ingest,
    http::api_error,
    jobs::{self, Run},
    model_store,
    model_store::safe_id,
    training::{self, Checkpoints},
    AppState,
};
use anyhow::{anyhow, Context, Result};
use axum::{
    body::Body,
    extract::{rejection::JsonRejection, Path, State},
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use hmmly_compute_cuda::CudaRuntime;
use hmmly_dataset::DatasetManifest;
use hmmly_ml_audio::train::{self, CpuTrainer, Data, RunEnd, TrainEngine};
use hmmly_ml_audio::{
    artifact::MusicTransformer,
    config::{GeneratorConfig, Shape},
};
use hmmly_ml_audio_cuda::{CudaTrainer, Matmul};
use hmmly_ml_audio_wgpu::WgpuTrainer;
use hmmly_ml_session::ArtifactStore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::{Path as FsPath, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};
use tokio::sync::RwLock;

static JOB_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/capabilities", get(capabilities_report))
        .route("/models/transformer/initialize", post(initialize))
        .route("/models/transformer/fit", post(fit))
        .route("/models/transformer/train", post(start_training))
        .route(
            "/models/transformer/training-jobs/{job_id}",
            get(training_status).post(cancel_training),
        )
        .route(
            "/models/transformer/training-jobs/{job_id}/settings",
            post(update_training_settings),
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

async fn capabilities_report() -> Response {
    match tokio::task::spawn_blocking(capabilities::report).await {
        Ok(report) => Json(report).into_response(),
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
    shape: Shape,
    /// What will train it, as the training request names it.
    backend: Backend,
    cards: Vec<u32>,
}

#[derive(Deserialize)]
struct FitRequest {
    model_id: String,
    /// The size of the model to be created, if none of that name exists.
    shape: Option<Shape>,
    work: Work,
    backend: Backend,
    cards: Vec<u32>,
}

/// Why the chosen cards cannot hold a model, before anything is started.
async fn fit(
    State(s): State<AppState>,
    payload: std::result::Result<Json<FitRequest>, JsonRejection>,
) -> Response {
    let request = json_body!(payload);
    if model_store::model_id(&request.model_id).is_err() {
        return invalid_id();
    }
    let chosen = match compute::chosen(compute::offers(), request.backend, &request.cards) {
        Ok(chosen) => chosen,
        Err(message) => return compute::invalid(message),
    };
    let store = s.jobs.artifacts();
    let checked = tokio::task::spawn_blocking(move || {
        let config = match model_store::read(store.as_ref(), &request.model_id)? {
            Some(weights) => model_store::transformer(&weights)?.1,
            None => {
                let Some(shape) = request.shape else {
                    return Ok(());
                };
                let precision = compute::new_model_precision(
                    compute::offers(),
                    request.backend,
                    &request.cards,
                )?;
                GeneratorConfig::new(shape, precision)
            }
        };
        capabilities::check_fits_all(&chosen, &config, request.work)
    })
    .await;
    match checked {
        Ok(checked) => {
            let warning = checked.err().map(|error| format!("{error:#}"));
            Json(json!({ "warning": warning })).into_response()
        }
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "FIT_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

async fn initialize(
    State(s): State<AppState>,
    payload: std::result::Result<Json<InitializeRequest>, JsonRejection>,
) -> Response {
    let request = json_body!(payload);
    let Ok(id) = model_store::model_id(&request.model_id) else {
        return invalid_id();
    };
    let chosen = match compute::chosen(compute::offers(), request.backend, &request.cards) {
        Ok(chosen) => chosen,
        Err(message) => return compute::invalid(message),
    };
    let precision =
        match compute::new_model_precision(compute::offers(), request.backend, &request.cards) {
            Ok(precision) => precision,
            Err(error) => return compute::invalid(format!("{error:#}")),
        };
    let config = GeneratorConfig::new(request.shape, precision);
    let store = s.jobs.artifacts();
    let lease = match Lease::acquire([Claim::Model(request.model_id.clone())]) {
        Ok(lease) => lease,
        Err(taken) => return claims::busy_response(taken),
    };
    match model_store::latest(store.as_ref(), &id) {
        Ok(None) => {}
        Ok(Some(_)) => {
            return api_error(
                StatusCode::CONFLICT,
                "MODEL_EXISTS",
                "A model with this name already exists. Delete it first or choose another name.",
            )
        }
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "TRANSFORMER_INITIALIZATION_FAILED",
                format!("{error:#}"),
            )
        }
    }
    let result = tokio::task::spawn_blocking(move || {
        let _lease = lease;
        let parameter_count = config.parameter_count()?;
        capabilities::check_fits_all(&chosen, &config, Work::Train)?;
        let mut bytes = Vec::new();
        MusicTransformer::initialize(&request.model_id, config.clone(), request.seed)?
            .save(&mut bytes)?;
        model_store::put(store.as_ref(), &id, 1, |sink| Ok(sink.write_all(&bytes)?))?;
        Ok::<_, anyhow::Error>(json!({
            "model_id": request.model_id,
            "config": config,
            "parameter_count": parameter_count,
            "artifact_bytes": bytes.len(),
        }))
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

    /// Tokenize new items and pack the examples for the current manifest.
    fn prepare(&self) -> Result<Vec<codec_training_data::TrainingExample>> {
        let total = self.manifest.items.len();
        let card = *self.cards.first().context("No card was chosen.")?;
        let items = codec_runtime::tokenize_dataset(
            &self.root,
            &self.manifest,
            (self.backend, card),
            |done| {
                self.status(
                    "preparing",
                    json!({"items_done": done, "items_total": total}),
                );
                !self.run.cancelled()
            },
        )?;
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
        let checkpoints = Checkpoints {
            store: self.store.as_ref(),
            job: &self.job_id,
        };
        let weights = model_store::read(self.store.as_ref(), &self.model_id)?
            .context("The model is no longer stored.")?;
        let (mut model, optimizer) =
            training::starting_point(&weights, &checkpoints, self.resume, |model, source| {
                Ok(train::load_optimizer(model, source)?)
            })?;
        drop(weights);
        if model.model_id() != self.model_id {
            return Err(anyhow!(
                "The checkpoint of this job belongs to the model '{}'.",
                model.model_id()
            ));
        }
        model.set_decode_scale(training::decode_scale(prepared))?;
        let data = Data {
            train: &train_split,
            validation: &validation,
        };
        match self.backend {
            Backend::Cpu => {
                let mut engine = CpuTrainer::new(model, optimizer)?;
                self.run_on(&mut engine, data, &checkpoints, None)
            }
            Backend::Cuda => {
                let runtimes = self
                    .cards
                    .iter()
                    .map(|&card| {
                        CudaRuntime::new(card)
                            .with_context(|| format!("Cannot use CUDA card {card}."))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let matmul = Matmul::best(&runtimes)?;
                let mut engine = CudaTrainer::with_matmul(&runtimes, model, optimizer, matmul)?;
                self.run_on(&mut engine, data, &checkpoints, Some(matmul.name()))
            }
            Backend::Wgpu => {
                let card = *self.cards.first().context("No card was chosen.")?;
                let Device::Wgpu(device) = Device::open(Backend::Wgpu, card)? else {
                    return Err(anyhow!("No Vulkan card."));
                };
                let mut engine = pollster::block_on(WgpuTrainer::new(&device, model, optimizer))?;
                self.run_on(&mut engine, data, &checkpoints, None)
            }
        }
    }

    /// Train on `engine` to the end and publish what it learned.
    fn run_on(
        &self,
        engine: &mut impl TrainEngine,
        data: Data<'_>,
        checkpoints: &Checkpoints<'_>,
        matmul: Option<&'static str>,
    ) -> Result<()> {
        let end = training::run(
            engine,
            data,
            checkpoints,
            || self.settings_now(),
            || self.run.cancelled(),
            |state, mut progress| {
                training::set_field(&mut progress, "matmul", json!(matmul));
                self.status(state, progress)
            },
        )?;
        match end {
            RunEnd::Cancelled => Ok(()),
            RunEnd::Completed { validation_loss } => {
                let steps = engine.steps();
                self.publish(
                    pollster::block_on(engine.snapshot())?.0,
                    json!({"step": steps, "validation_loss": validation_loss}),
                )
            }
        }
    }

    /// Publish the finished weights as the model's next version.
    fn publish(
        &self,
        model: &hmmly_ml_audio::artifact::MusicTransformer,
        mut outcome: Value,
    ) -> Result<()> {
        let mut bytes = Vec::new();
        model.save(&mut bytes)?;
        if model_store::transformer(&bytes)?.0 != self.model_id {
            return Err(anyhow!("The trained model does not carry its name."));
        }
        let version = model_store::add_version(self.store.as_ref(), &self.model_id, &bytes)?;
        training::set_field(&mut outcome, "model_version", json!(version));
        let cleanup = match remove_trained_sources(&self.dataset_lock, &self.root, &self.manifest) {
            Ok(removed) => json!({"completed": true, "removed_objects": removed}),
            Err(error) => json!({"completed": false, "error": format!("{error:#}")}),
        };
        training::set_field(&mut outcome, "source_audio_cleanup", cleanup);
        self.status("running", outcome);
        self.run.complete()
    }

    fn work(&self) {
        let result = self.run.begin().and_then(|()| {
            let prepared = self.prepare()?;
            if self.run.cancelled() {
                return Ok(());
            }
            self.train(&prepared)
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
    payload: std::result::Result<Json<TrainingRequest>, JsonRejection>,
) -> Response {
    let request = json_body!(payload);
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
        let config = model_store::transformer(&weights)?.1;
        // Examples are whole chunks with their start token.
        let chunk = hmmly_codec_tokens::FRAMES_PER_CHUNK as u64;
        if (config.chunk_frames as u64) < chunk || config.context_frames as u64 <= chunk {
            return Err(anyhow!("Training needs chunk_frames of at least {chunk} and more context_frames than that."));
        }
        capabilities::check_fits_all(&chosen, &config, Work::Train)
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
    if request.resume && !matches!(checkpoints.can_resume(), Ok(true)) {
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
        run,
    };
    tokio::task::spawn_blocking(move || {
        let _lease = lease;
        job.work();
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

/// Answer with what the newest run of `name` last reported.
pub(crate) fn job_status(state: &AppState, kind: jobs::Kind, name: &str) -> Response {
    match state.jobs.status(kind, name) {
        Ok(Some(status)) => Json(status).into_response(),
        Ok(None) => job_not_found(),
        Err(error) => store_failed(&error),
    }
}

pub(crate) fn cancel_job(state: &AppState, kind: jobs::Kind, name: &str) -> Response {
    match state.jobs.cancel(kind, name) {
        Ok(jobs::Cancel::Requested) => Json(json!({"cancel_requested": true})).into_response(),
        Ok(jobs::Cancel::Ended) => api_error(
            StatusCode::CONFLICT,
            "JOB_NOT_ACTIVE",
            "The job has already ended.",
        ),
        Ok(jobs::Cancel::Missing) => job_not_found(),
        Err(error) => store_failed(&error),
    }
}

pub(crate) fn job_not_found() -> Response {
    api_error(
        StatusCode::NOT_FOUND,
        "JOB_NOT_FOUND",
        "Job does not exist.",
    )
}

fn store_failed(error: &anyhow::Error) -> Response {
    api_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "JOB_STORE_FAILED",
        format!("{error:#}"),
    )
}

async fn training_status(State(s): State<AppState>, Path(job_id): Path<String>) -> Response {
    if !safe_id(&job_id) {
        return invalid_id();
    }
    job_status(&s, jobs::Kind::Training, &job_id)
}

async fn cancel_training(State(s): State<AppState>, Path(job_id): Path<String>) -> Response {
    if !safe_id(&job_id) {
        return invalid_id();
    }
    cancel_job(&s, jobs::Kind::Training, &job_id)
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
    Path(job_id): Path<String>,
    payload: std::result::Result<Json<SettingsUpdate>, JsonRejection>,
) -> Response {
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
