mod audio_decode;
mod audio_preprocess;
mod capabilities;
mod codec_evaluation;
mod codec_runtime;
mod codec_training_data;
mod dataset_ingest;
mod dataset_manifest;
mod generation;
mod generator_architecture;
mod gpu_check;
mod model_library;
mod model_publish;
mod model_registry;
mod neural_artifact;
mod sequence_packing;
mod training;
mod transformer;

use dataset_manifest::DatasetManifest;
use subtle::ConstantTimeEq;

use anyhow::{anyhow, Result};
use axum::{
    body::{to_bytes, Body},
    extract::{rejection::JsonRejection, Path, State},
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post, put},
    Json, Router,
};
use cudarc::{
    driver::{CudaContext, CudaFunction, LaunchConfig, PushKernelArg},
    nvrtc::compile_ptx,
};
use model_library::ModelLibrary;
use model_registry::{
    ModelArtifact, ModelRegistry, ModelType, TrainingMetadata, CURRENT_FORMAT_VERSION,
};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, fs, path::PathBuf, sync::Arc};
use tokio::sync::RwLock;

use tower_http::{cors::CorsLayer, limit::RequestBodyLimitLayer};

#[derive(Serialize)]
struct ApiErrorBody {
    error: ApiErrorDetail,
}

#[derive(Serialize)]
struct ApiErrorDetail {
    name: &'static str,
    code: &'static str,
    message: String,
}

fn api_error(status: StatusCode, code: &'static str, message: impl Into<String>) -> Response {
    (
        status,
        Json(ApiErrorBody {
            error: ApiErrorDetail {
                name: "Error",
                code,
                message: message.into(),
            },
        }),
    )
        .into_response()
}

#[derive(Clone, Serialize, Deserialize)]
struct Model {
    version: u64,
    bins: usize,
    mean: Vec<f32>,
    transitions: Vec<Vec<f32>>,
    frames_learned: usize,
}

impl Default for Model {
    fn default() -> Self {
        Self {
            version: 0,
            bins: 513,
            mean: vec![0.0; 513],
            transitions: Vec::new(),
            frames_learned: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct PreprocessingConfig {
    sample_rate: u32,
    fft_size: u32,
    hop_size: u32,
    max_frequency: u32,
}
impl PreprocessingConfig {
    fn validate(&self) -> Result<()> {
        // The current spectral synthesis kernel emits 22.05 kHz audio and
        // derives its hop from NFFT/4. Reject configurations it cannot honor.
        if self.sample_rate != 22050
            || !(256..=4096).contains(&self.fft_size)
            || !self.fft_size.is_power_of_two()
            || self.hop_size != self.fft_size / 4
            || self.max_frequency == 0
            || self.max_frequency > self.sample_rate / 2
        {
            return Err(anyhow!("Unsupported spectral preprocessing configuration. This backend currently requires 22050 Hz, a power-of-two FFT size from 256 to 4096, hop size equal to FFT size / 4, and max frequency no higher than Nyquist."));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct CreateTrainingSessionRequest {
    model_type: ModelType,
    preprocessing: serde_json::Value,
}
#[derive(Clone)]
struct TrainingSession {
    model_type: ModelType,
    preprocessing: serde_json::Value,
    active_model_id: String,
}
#[derive(Deserialize)]
struct TrainRequest {
    model_type: ModelType,
    training_session_id: String,
    #[serde(default)]
    frames: Option<Vec<Vec<f32>>>,
    /// Model-specific training payload. Spectral model uses an array of
    /// spectral frames; future runtimes may define token or tensor payloads.
    #[serde(default)]
    input: Option<serde_json::Value>,
    #[serde(default)]
    metadata: Vec<serde_json::Value>,
}
#[derive(Deserialize)]
struct CreateModelRequest {
    model_id: String,
    name: String,
}
#[derive(Deserialize)]
struct GenerateRequest {
    model_id: String,
    seconds: Option<f32>,
    temperature: Option<f32>,
}
#[derive(Deserialize)]
struct ParseFilenameMetadataRequest {
    items: Vec<ParseFilenameMetadataItem>,
}
#[derive(Deserialize)]
struct ParseFilenameMetadataItem {
    item_id: String,
    filename: String,
    kind: dataset_manifest::FilenameKind,
}
#[derive(Deserialize)]
struct AssignDatasetSplitsRequest {
    seed: String,
    train_ratio: f64,
    validation_ratio: f64,
    test_ratio: f64,
}

struct GpuEngine {
    context: Arc<CudaContext>,
    _module: Arc<cudarc::driver::CudaModule>,
    train_mean: CudaFunction,
    train_transitions: CudaFunction,
    generate_spectra: CudaFunction,
    synthesize_audio: CudaFunction,
}

impl GpuEngine {
    fn new() -> Result<Self> {
        // CUDA max 12.9.2 is required. NVRTC is loaded from the installed CUDA toolkit.
        // CUDA is mandatory. Startup fails if no device is available.
        let context =
            CudaContext::new(0).map_err(|e| anyhow!("CUDA initialization failed: {e}"))?;

        let ptx = compile_ptx(include_str!("kernels.cu"))
            .map_err(|e| anyhow!("NVRTC compilation failed: {e}"))?;

        let module = context.load_module(ptx)?;

        let train_mean = module.load_function("train_mean")?;
        let train_transitions = module.load_function("train_transitions")?;

        let generate_spectra = module.load_function("generate_spectra")?;

        let synthesize_audio = module.load_function("synthesize_audio")?;

        Ok(Self {
            context,
            _module: module,
            train_mean,
            train_transitions,
            generate_spectra,
            synthesize_audio,
        })
    }

    fn train(&self, model: &mut Model, frames: &[Vec<f32>]) -> Result<()> {
        let bins = model.bins;

        let frame_count = frames.len();
        if model.frames_learned > i32::MAX as usize
            || frame_count > i32::MAX as usize - model.frames_learned
        {
            return Err(anyhow!("The cumulative training frame count exceeds the CUDA kernel's supported integer range."));
        }

        let flat: Vec<f32> = frames.iter().flat_map(|f| f.iter().copied()).collect();

        let frame_count_i = frame_count as i32;
        let bins_i = bins as i32;
        let old_count = model.frames_learned as i32;

        let stride = (frame_count / 4096).max(1);

        let pair_count = if model.transitions.len() >= 8192 {
            0
        } else {
            ((frame_count - 1).div_ceil(stride)).min(8192 - model.transitions.len())
        };

        let stream = self.context.default_stream();

        // Upload training material to the GPU.
        let frames_dev = stream.clone_htod(&flat)?;
        let old_mean_dev = stream.clone_htod(&model.mean)?;

        // GPU mean calculation.
        let mut mean_dev = stream.alloc_zeros::<f32>(bins)?;

        let mut builder = stream.launch_builder(&self.train_mean);

        builder.arg(&mut mean_dev);
        builder.arg(&frames_dev);
        builder.arg(&old_mean_dev);
        builder.arg(&frame_count_i);
        builder.arg(&bins_i);
        builder.arg(&old_count);

        unsafe {
            builder.launch(LaunchConfig::for_num_elems(bins as u32))?;
        }

        // GPU transition calculation.
        if pair_count > 0 {
            let pair_count_i = pair_count as i32;
            let stride_i = stride as i32;

            let mut transitions_dev = stream.alloc_zeros::<f32>(pair_count * bins)?;

            let mut builder = stream.launch_builder(&self.train_transitions);

            builder.arg(&mut transitions_dev);
            builder.arg(&frames_dev);
            builder.arg(&frame_count_i);
            builder.arg(&bins_i);
            builder.arg(&stride_i);
            builder.arg(&pair_count_i);

            unsafe {
                builder.launch(LaunchConfig::for_num_elems(pair_count as u32))?;
            }

            // Only transfer the completed model representation back.
            let new_transitions: Vec<f32> = stream.clone_dtoh(&transitions_dev)?;

            for row in new_transitions.chunks_exact(bins) {
                model.transitions.push(row.to_vec());
            }
        }

        model.mean = stream.clone_dtoh(&mean_dev)?;

        model.frames_learned += frame_count;
        model.version += 1;

        Ok(())
    }

    fn generate(&self, model: &Model, seconds: f32, temperature: f32) -> Result<Vec<f32>> {
        let bins = model.bins;

        let nfft = (bins - 1) * 2;
        let hop = nfft / 4;

        let frame_count = ((seconds * 22050.0) as usize / hop).clamp(8, 110_000);

        let total_samples = frame_count * hop + nfft;

        let bins_i = bins as i32;
        let frames_i = frame_count as i32;
        let nfft_i = nfft as i32;
        let hop_i = hop as i32;
        let transitions_i = model.transitions.len() as i32;

        let stream = self.context.default_stream();

        let mean_dev = stream.clone_htod(&model.mean)?;

        let transitions_flat: Vec<f32> = if model.transitions.is_empty() {
            vec![0.0]
        } else {
            model
                .transitions
                .iter()
                .flat_map(|row| row.iter().copied())
                .collect()
        };

        let transitions_dev = stream.clone_htod(&transitions_flat)?;

        // All generated spectral coefficients are calculated on CUDA.
        let mut spectra_dev = stream.alloc_zeros::<f32>(frame_count * bins)?;

        let mut builder = stream.launch_builder(&self.generate_spectra);

        builder.arg(&mut spectra_dev);
        builder.arg(&mean_dev);
        builder.arg(&transitions_dev);
        builder.arg(&bins_i);
        builder.arg(&frames_i);
        builder.arg(&transitions_i);
        builder.arg(&temperature);

        unsafe {
            builder.launch(LaunchConfig::for_num_elems((frame_count * bins) as u32))?;
        }

        // Inverse spectral reconstruction and overlap-add on CUDA.
        let mut audio_dev = stream.alloc_zeros::<f32>(total_samples)?;

        let samples_i = total_samples as i32;

        let mut builder = stream.launch_builder(&self.synthesize_audio);

        builder.arg(&mut audio_dev);
        builder.arg(&spectra_dev);
        builder.arg(&bins_i);
        builder.arg(&frames_i);
        builder.arg(&nfft_i);
        builder.arg(&hop_i);

        unsafe {
            builder.launch(LaunchConfig::for_num_elems(samples_i as u32))?;
        }

        // Transfer final PCM to the CPU only for WAV serialization.
        Ok(stream.clone_dtoh(&audio_dev)?)
    }
}

/// Model-specific execution contract. Each model family owns its weight schema,
/// validation, training and generation implementation; HTTP handlers only
/// dispatch through this interface. New model families can be added without
/// adding model-specific branches to the request handlers.
trait ModelRuntime: Send + Sync {
    fn model_type(&self) -> ModelType;
    fn sample_rate(&self) -> u32;
    fn validate_weights(&self, weights: &serde_json::Value) -> Result<()>;
    fn validate_preprocessing(&self, config: &serde_json::Value) -> Result<()>;
    fn validate_training_input(
        &self,
        input: &serde_json::Value,
        config: &serde_json::Value,
    ) -> Result<usize>;
    fn train(
        &self,
        gpu: &GpuEngine,
        weights: &mut serde_json::Value,
        input: &serde_json::Value,
    ) -> Result<()>;
    fn generate(
        &self,
        gpu: &GpuEngine,
        weights: &serde_json::Value,
        seconds: f32,
        temperature: f32,
    ) -> Result<Vec<f32>>;
}

struct SpectralRuntime;

impl ModelRuntime for SpectralRuntime {
    fn model_type(&self) -> ModelType {
        ModelType::Spectral
    }
    fn sample_rate(&self) -> u32 {
        22050
    }

    fn validate_weights(&self, weights: &serde_json::Value) -> Result<()> {
        let model: Model = serde_json::from_value(weights.clone())?;
        if !valid_spectral_model(&model) {
            return Err(anyhow!("Invalid Spectral model weights."));
        }
        Ok(())
    }

    fn validate_preprocessing(&self, config: &serde_json::Value) -> Result<()> {
        let config: PreprocessingConfig = serde_json::from_value(config.clone())?;
        config.validate()
    }

    fn validate_training_input(
        &self,
        input: &serde_json::Value,
        config: &serde_json::Value,
    ) -> Result<usize> {
        let config: PreprocessingConfig = serde_json::from_value(config.clone())?;
        config.validate()?;
        let frames: Vec<Vec<f32>> = serde_json::from_value(input.clone())?;
        if frames.len() < 2 || frames.len() > 50000 {
            return Err(anyhow!("Expected 2..50000 spectral frames."));
        }
        let expected_bins = config.fft_size as usize / 2 + 1;
        if frames.iter().any(|frame| {
            frame.len() != expected_bins || frame.iter().any(|value| !value.is_finite())
        }) {
            return Err(anyhow!(
                "Spectral frame dimensions or values do not match the preprocessing configuration."
            ));
        }
        Ok(frames.len())
    }

    fn train(
        &self,
        gpu: &GpuEngine,
        weights: &mut serde_json::Value,
        input: &serde_json::Value,
    ) -> Result<()> {
        let frames: Vec<Vec<f32>> = serde_json::from_value(input.clone())?;
        let mut model: Model = serde_json::from_value(weights.clone())?;
        if !valid_spectral_model(&model) {
            return Err(anyhow!("Invalid Spectral model weights."));
        }
        let bins = frames[0].len();
        if model.bins != bins {
            model = Model {
                bins,
                mean: vec![0.0; bins],
                ..Model::default()
            };
        }
        gpu.train(&mut model, &frames)?;
        *weights = serde_json::to_value(model)?;
        Ok(())
    }

    fn generate(
        &self,
        gpu: &GpuEngine,
        weights: &serde_json::Value,
        seconds: f32,
        temperature: f32,
    ) -> Result<Vec<f32>> {
        let model: Model = serde_json::from_value(weights.clone())?;
        if !valid_spectral_model(&model) {
            return Err(anyhow!("Invalid Spectral model weights."));
        }
        if model.frames_learned == 0 {
            return Err(anyhow!("Train the model before generating audio."));
        }
        gpu.generate(&model, seconds, temperature)
    }
}

#[derive(Clone)]
struct ModelRuntimeRegistry {
    runtimes: HashMap<ModelType, Arc<dyn ModelRuntime>>,
}

impl Default for ModelRuntimeRegistry {
    fn default() -> Self {
        let spectral: Arc<dyn ModelRuntime> = Arc::new(SpectralRuntime);
        Self {
            runtimes: HashMap::from([(spectral.model_type(), spectral)]),
        }
    }
}

impl ModelRuntimeRegistry {
    fn resolve(&self, model_type: ModelType) -> Result<Arc<dyn ModelRuntime>> {
        self.runtimes.get(&model_type).cloned().ok_or_else(|| {
            anyhow!(
                "Model type '{}' has no registered execution runtime.",
                model_type.as_str()
            )
        })
    }

    #[cfg(test)]
    fn supports(&self, model_type: ModelType) -> bool {
        self.runtimes.contains_key(&model_type)
    }
}

#[derive(Clone)]
struct AppState {
    model: Arc<RwLock<Model>>,
    gpu: Arc<GpuEngine>,
    token: String,
    path: PathBuf,
    dataset_dir: PathBuf,
    registry: Arc<ModelRegistry>,
    runtimes: Arc<ModelRuntimeRegistry>,
    library: ModelLibrary,
    active_model_id: Arc<RwLock<String>>,
    training_sessions: Arc<RwLock<HashMap<String, TrainingSession>>>,
    /// Read-held by work that writes dataset files; write-held by deletion.
    dataset_lock: Arc<RwLock<()>>,
}

const MIN_API_TOKEN_CHARS: usize = 32;

/// Values published in this repository or its history. They are long enough to
/// pass the length check, so anyone could use them: never accept them.
const PUBLISHED_API_TOKENS: [&str; 3] = [
    "REPLACE_WITH_A_LONG_RANDOM_SECRET",
    "REPLACE_WITH_A_LONG_RANDOM_APPLICATION_TOKEN",
    "0123456789abcdef0123456789abcdef",
];

/// The server never runs without authentication.
fn require_api_token(value: Option<String>) -> Result<String> {
    value
        .filter(|token| token.chars().count() >= MIN_API_TOKEN_CHARS)
        .filter(|token| !PUBLISHED_API_TOKENS.contains(&token.as_str()))
        .ok_or_else(|| anyhow!("API_TOKEN must be a secret of your own with at least {MIN_API_TOKEN_CHARS} characters."))
}

fn authorized(headers: &HeaderMap, token: &str) -> bool {
    headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .is_some_and(|supplied| supplied.as_bytes().ct_eq(token.as_bytes()).into())
}

async fn validate_dataset_manifest(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<DatasetManifest>, JsonRejection>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let _guard = s.dataset_lock.clone().read_owned().await;
    let Json(mut manifest) = match payload {
        Ok(value) => value,
        Err(error) => {
            return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", format!("{error}"))
        }
    };
    // Submitting more tracks for an existing dataset adds them to it.
    if let Ok(stored) = dataset_ingest::load_manifest(&s.dataset_dir, &manifest.dataset_id).await {
        if let Err(error) = manifest.add_stored_items(stored) {
            return api_error(StatusCode::CONFLICT, "DATASET_ITEM_CONFLICT", error);
        }
    }
    if let Err(error) = manifest.validate() {
        return api_error(StatusCode::BAD_REQUEST, "INVALID_DATASET_MANIFEST", error);
    }
    if let Err(error) = dataset_ingest::save_manifest(&s.dataset_dir, &manifest).await {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "DATASET_MANIFEST_STORE_FAILED",
            format!("{error:#}"),
        );
    }

    let mut train_items = 0usize;
    let mut validation_items = 0usize;
    let mut test_items = 0usize;
    let mut total_duration_ms = 0u64;
    for item in &manifest.items {
        total_duration_ms = total_duration_ms.saturating_add(item.duration_ms);
        match item.split {
            dataset_manifest::DatasetSplit::Train => train_items += 1,
            dataset_manifest::DatasetSplit::Validation => validation_items += 1,
            dataset_manifest::DatasetSplit::Test => test_items += 1,
        }
    }

    Json(serde_json::json!({
        "valid": true,
        "manifest_version": manifest.manifest_version,
        "dataset_id": manifest.dataset_id,
        "item_count": manifest.items.len(),
        "total_duration_ms": total_duration_ms,
        "splits": {
            "train": train_items,
            "validation": validation_items,
            "test": test_items
        },
        "rights_review_required": true,
        "note": "Validation checks declarations and metadata only; it does not verify licenses or inspect audio bytes."
    })).into_response()
}

async fn parse_dataset_filenames(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(dataset_id): Path<String>,
    payload: std::result::Result<Json<ParseFilenameMetadataRequest>, JsonRejection>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let _guard = s.dataset_lock.clone().read_owned().await;
    let Json(request) = match payload {
        Ok(value) => value,
        Err(error) => {
            return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", format!("{error}"))
        }
    };
    if request.items.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "EMPTY_FILENAME_BATCH",
            "Provide at least one item filename.",
        );
    }
    let mut manifest = match dataset_ingest::load_manifest(&s.dataset_dir, &dataset_id).await {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "DATASET_MANIFEST_NOT_FOUND",
                format!("{error:#}"),
            )
        }
    };
    let mut seen = std::collections::HashSet::new();
    let mut parsed_count = 0usize;
    for entry in request.items {
        if !seen.insert(entry.item_id.clone()) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "DUPLICATE_FILENAME_ITEM",
                format!("Item '{}' appears more than once.", entry.item_id),
            );
        }
        let item = match manifest
            .items
            .iter_mut()
            .find(|item| item.item_id == entry.item_id)
        {
            Some(value) => value,
            None => {
                return api_error(
                    StatusCode::NOT_FOUND,
                    "DATASET_ITEM_NOT_FOUND",
                    format!("Item '{}' is not in this manifest.", entry.item_id),
                )
            }
        };
        let parsed = match dataset_manifest::parse_filename_metadata(&entry.filename, entry.kind) {
            Ok(value) => value,
            Err(error) => {
                return api_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "FILENAME_METADATA_PARSE_FAILED",
                    format!("{}: {error}", entry.item_id),
                )
            }
        };
        for (key, value) in parsed {
            item.metadata.entry(key).or_insert(value);
        }
        parsed_count += 1;
    }
    if let Err(error) = manifest.validate() {
        return api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "UPDATED_MANIFEST_INVALID",
            error,
        );
    }
    if let Err(error) = dataset_ingest::save_manifest(&s.dataset_dir, &manifest).await {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "DATASET_MANIFEST_STORE_FAILED",
            format!("{error:#}"),
        );
    }
    Json(serde_json::json!({
        "updated": true,
        "dataset_id": manifest.dataset_id,
        "parsed_item_count": parsed_count,
        "note": "Filename-derived descriptive metadata was added only where keys were absent; artist names are not stable artist IDs."
    })).into_response()
}

async fn assign_dataset_splits(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(dataset_id): Path<String>,
    payload: std::result::Result<Json<AssignDatasetSplitsRequest>, JsonRejection>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let guard = Arc::new(s.dataset_lock.clone().read_owned().await);
    let Json(request) = match payload {
        Ok(value) => value,
        Err(error) => {
            return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", format!("{error}"))
        }
    };
    let mut manifest = match dataset_ingest::load_manifest(&s.dataset_dir, &dataset_id).await {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "DATASET_MANIFEST_NOT_FOUND",
                format!("{error:#}"),
            )
        }
    };

    // Keep the CPU-only grouping/sorting work outside the async request future.
    // Besides avoiding executor stalls on large manifests, this keeps all
    // synchronous assignment temporaries within the blocking task.
    let seed = request.seed.clone();
    let train_ratio = request.train_ratio;
    let validation_ratio = request.validation_ratio;
    let test_ratio = request.test_ratio;
    let assignment = tokio::task::spawn_blocking(move || {
        let _guard = guard;
        dataset_manifest::assign_splits(
            &mut manifest.items,
            &seed,
            train_ratio,
            validation_ratio,
            test_ratio,
        )
        .map_err(|error| error.to_string())?;
        manifest.validate().map_err(|error| error.to_string())?;

        let mut counts = [0usize; 3];
        for item in &manifest.items {
            match item.split {
                dataset_manifest::DatasetSplit::Train => counts[0] += 1,
                dataset_manifest::DatasetSplit::Validation => counts[1] += 1,
                dataset_manifest::DatasetSplit::Test => counts[2] += 1,
            }
        }
        Ok::<_, String>((manifest, counts))
    })
    .await;

    let (manifest, counts) = match assignment {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => {
            return api_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "DATASET_SPLIT_ASSIGNMENT_FAILED",
                error,
            )
        }
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "DATASET_SPLIT_ASSIGNMENT_TASK_FAILED",
                format!("{error}"),
            )
        }
    };
    if let Err(error) = dataset_ingest::save_manifest(&s.dataset_dir, &manifest).await {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "DATASET_MANIFEST_STORE_FAILED",
            format!("{error:#}"),
        );
    }

    Json(serde_json::json!({
        "assigned": true,
        "dataset_id": manifest.dataset_id,
        "seed": request.seed,
        "ratios": {
            "train": request.train_ratio,
            "validation": request.validation_ratio,
            "test": request.test_ratio
        },
        "item_count": manifest.items.len(),
        "splits": {
            "train": counts[0],
            "validation": counts[1],
            "test": counts[2]
        },
        "rights_review_required": true,
        "note": "Assignments are persisted, but artist identity and rights declarations still require human review before training."
    })).into_response()
}

async fn dataset_status(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(dataset_id): Path<String>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    match dataset_ingest::dataset_status(&s.dataset_dir, &dataset_id).await {
        Ok(status) => Json(status).into_response(),
        Err(error) => api_error(
            StatusCode::NOT_FOUND,
            "DATASET_STATUS_UNAVAILABLE",
            format!("{error:#}"),
        ),
    }
}

async fn evaluate_dataset_codecs(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(dataset_id): Path<String>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let guard = Arc::new(s.dataset_lock.clone().read_owned().await);
    let manifest = match dataset_ingest::load_manifest(&s.dataset_dir, &dataset_id).await {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "DATASET_MANIFEST_NOT_FOUND",
                format!("{error:#}"),
            )
        }
    };
    let root = s.dataset_dir.clone();
    match tokio::task::spawn_blocking(move || {
        let _guard = guard;
        codec_evaluation::evaluate_dataset(&root, &manifest)
    })
    .await
    {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(error)) => api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "CODEC_EVALUATION_FAILED",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "CODEC_EVALUATION_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

async fn delete_dataset(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(dataset_id): Path<String>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let Ok(guard) = s.dataset_lock.clone().try_write_owned() else {
        return api_error(
            StatusCode::CONFLICT,
            "DATASET_BUSY",
            "Dataset work is in progress. Try again when it has finished.",
        );
    };
    if transformer::gpu_busy() {
        return api_error(
            StatusCode::CONFLICT,
            "DATASET_BUSY",
            "Training or generation is running. Cancel it or wait before deleting a dataset.",
        );
    }
    if let Err(error) = dataset_ingest::load_manifest(&s.dataset_dir, &dataset_id).await {
        return api_error(
            StatusCode::NOT_FOUND,
            "DATASET_MANIFEST_NOT_FOUND",
            format!("{error:#}"),
        );
    }
    let root = s.dataset_dir.clone();
    match tokio::task::spawn_blocking(move || {
        let _guard = guard;
        dataset_ingest::delete_dataset(&root, &dataset_id)
    })
    .await
    {
        Ok(Ok(deleted)) => Json(deleted).into_response(),
        Ok(Err(error)) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "DATASET_DELETE_FAILED",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "DATASET_DELETE_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

async fn dataset_item_availability(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path((dataset_id, item_id)): Path<(String, String)>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let _guard = s.dataset_lock.clone().read_owned().await;
    let item = match dataset_ingest::load_manifest_item(&s.dataset_dir, &dataset_id, &item_id).await
    {
        Ok(item) => item,
        Err(error) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "DATASET_ITEM_NOT_REGISTERED",
                format!("{error:#}"),
            )
        }
    };
    match dataset_ingest::reuse_existing_object(&s.dataset_dir, &dataset_id, &item).await {
        Ok(Some(receipt)) => {
            Json(serde_json::json!({"available":true,"reused":true,"receipt":receipt}))
                .into_response()
        }
        Ok(None) => Json(serde_json::json!({"available":false,"reused":false})).into_response(),
        Err(error) => api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "EXISTING_AUDIO_OBJECT_INVALID",
            format!("{error:#}"),
        ),
    }
}

async fn create_dataset_upload(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path((dataset_id, item_id)): Path<(String, String)>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let _guard = s.dataset_lock.clone().read_owned().await;
    let item = match dataset_ingest::load_manifest_item(&s.dataset_dir, &dataset_id, &item_id).await
    {
        Ok(item) => item,
        Err(error) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "DATASET_ITEM_NOT_REGISTERED",
                format!("{error:#}"),
            )
        }
    };
    match dataset_ingest::create_upload_session(&s.dataset_dir, &dataset_id, &item).await {
        Ok(session) => (StatusCode::CREATED, Json(session)).into_response(),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "UPLOAD_SESSION_CREATE_FAILED",
            format!("{error:#}"),
        ),
    }
}

async fn dataset_upload_progress(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path((dataset_id, item_id, upload_id)): Path<(String, String, String)>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    match dataset_ingest::upload_progress(&s.dataset_dir, &dataset_id, &item_id, &upload_id).await {
        Ok(progress) => Json(progress).into_response(),
        Err(error) => api_error(
            StatusCode::NOT_FOUND,
            "UPLOAD_SESSION_UNAVAILABLE",
            format!("{error:#}"),
        ),
    }
}

async fn append_dataset_upload_chunk(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path((dataset_id, item_id, upload_id)): Path<(String, String, String)>,
    body: Body,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let _guard = s.dataset_lock.clone().read_owned().await;
    let offset = match headers
        .get("upload-offset")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
    {
        Some(value) => value,
        None => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "INVALID_UPLOAD_OFFSET",
                "Provide a numeric Upload-Offset header.",
            )
        }
    };
    let bytes = match to_bytes(body, dataset_ingest::UPLOAD_CHUNK_BYTES).await {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "UPLOAD_CHUNK_TOO_LARGE",
                format!("{error}"),
            )
        }
    };
    match dataset_ingest::append_upload_chunk(
        &s.dataset_dir,
        &dataset_id,
        &item_id,
        &upload_id,
        offset,
        bytes,
    )
    .await
    {
        Ok(progress) => Json(progress).into_response(),
        Err(error) => {
            let message = format!("{error:#}");
            let status = if message.contains("offset conflict") {
                StatusCode::CONFLICT
            } else if message.contains("exceeds the 512 MiB") {
                StatusCode::PAYLOAD_TOO_LARGE
            } else if message.contains("busy or locked") {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_REQUEST
            };
            api_error(status, "UPLOAD_CHUNK_FAILED", message)
        }
    }
}

async fn finalize_dataset_upload(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path((dataset_id, item_id, upload_id)): Path<(String, String, String)>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let _guard = s.dataset_lock.clone().read_owned().await;
    let item = match dataset_ingest::load_manifest_item(&s.dataset_dir, &dataset_id, &item_id).await
    {
        Ok(item) => item,
        Err(error) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "DATASET_ITEM_NOT_REGISTERED",
                format!("{error:#}"),
            )
        }
    };
    match dataset_ingest::finalize_upload(&s.dataset_dir, &dataset_id, &item_id, &upload_id, &item)
        .await
    {
        Ok(mut receipt) => {
            receipt.dataset_id = dataset_id;
            (StatusCode::CREATED, Json(receipt)).into_response()
        }
        Err(error) => api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "UPLOAD_FINALIZE_FAILED",
            format!("{error:#}"),
        ),
    }
}

async fn import_transformer_artifact(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(model_id): Path<String>,
    body: Body,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    if !neural_artifact::safe_id(&model_id) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_MODEL_ID",
            "Model ID contains unsupported characters.",
        );
    }
    let bytes = match to_bytes(body, 512 * 1024 * 1024).await {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "ARTIFACT_UPLOAD_FAILED",
                format!("{error}"),
            )
        }
    };
    let root = s.dataset_dir.clone();
    match tokio::task::spawn_blocking(move || -> Result<neural_artifact::NeuralArtifactManifest> {
        let directory = root.join("models").join("transformer").join(&model_id);
        fs::create_dir_all(&directory)?;
        let temporary = directory.join("import.safetensors.tmp");
        let destination = directory.join("weights.safetensors");
        fs::write(&temporary, &bytes)?;
        let manifest = match neural_artifact::validate(&temporary, Some(&model_id)) {
            Ok(value) => value,
            Err(error) => {
                let _ = fs::remove_file(&temporary);
                return Err(error);
            }
        };
        fs::rename(&temporary, &destination)?;
        Ok(manifest)
    })
    .await
    {
        Ok(Ok(manifest)) => {
            Json(serde_json::json!({"imported": true, "manifest": manifest})).into_response()
        }
        Ok(Err(error)) => api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "TRANSFORMER_ARTIFACT_INVALID",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "TRANSFORMER_ARTIFACT_IMPORT_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

async fn download_transformer_model(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(model_id): Path<String>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    if !neural_artifact::safe_id(&model_id) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_MODEL_ID",
            "Invalid model ID.",
        );
    }
    let path = s
        .dataset_dir
        .join("models")
        .join("transformer")
        .join(&model_id)
        .join("weights.safetensors");
    let validation_path = path.clone();
    let expected_model_id = model_id.clone();
    match tokio::task::spawn_blocking(move || {
        neural_artifact::validate(&validation_path, Some(&expected_model_id))
    })
    .await
    {
        Ok(Ok(_)) => {}
        Ok(Err(error)) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "TRANSFORMER_MODEL_NOT_FOUND",
                format!("{error:#}"),
            )
        }
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "TRANSFORMER_MODEL_VALIDATION_FAILED",
                format!("{error:#}"),
            )
        }
    }
    match tokio::fs::read(&path).await {
        Ok(bytes) => {
            let mut response = Response::new(Body::from(bytes));
            *response.status_mut() = StatusCode::OK;
            response.headers_mut().insert(
                axum::http::header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            response.headers_mut().insert(
                axum::http::header::CONTENT_DISPOSITION,
                HeaderValue::from_str(&format!("attachment; filename={model_id}.safetensors"))
                    .unwrap(),
            );
            response.headers_mut().insert(
                axum::http::header::CACHE_CONTROL,
                HeaderValue::from_static("no-store"),
            );
            response
        }
        Err(error) => api_error(
            StatusCode::NOT_FOUND,
            "TRANSFORMER_MODEL_READ_FAILED",
            format!("{error:#}"),
        ),
    }
}

async fn validate_transformer_artifact(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(model_id): Path<String>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    if !neural_artifact::safe_id(&model_id) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_MODEL_ID",
            "Model ID contains unsupported characters.",
        );
    }
    let path = s
        .dataset_dir
        .join("models")
        .join("transformer")
        .join(&model_id)
        .join("weights.safetensors");
    match tokio::task::spawn_blocking(move || neural_artifact::validate(&path, Some(&model_id)))
        .await
    {
        Ok(Ok(manifest)) => Json(manifest).into_response(),
        Ok(Err(error)) => api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "TRANSFORMER_ARTIFACT_INVALID",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "TRANSFORMER_ARTIFACT_VALIDATION_FAILED",
            format!("{error:#}"),
        ),
    }
}

async fn download_transformer_revision(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path((model_id, job_id)): Path<(String, String)>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    if !neural_artifact::safe_id(&model_id) || !neural_artifact::safe_id(&job_id) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_MODEL_OR_JOB_ID",
            "Invalid model or job ID.",
        );
    }
    let path = s
        .dataset_dir
        .join("models")
        .join("transformer")
        .join(&model_id)
        .join("revisions")
        .join(&job_id)
        .join("weights.safetensors");
    let validation_path = path.clone();
    let expected_model_id = model_id.clone();
    match tokio::task::spawn_blocking(move || {
        neural_artifact::validate(&validation_path, Some(&expected_model_id))
    })
    .await
    {
        Ok(Ok(_)) => {}
        Ok(Err(error)) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "TRANSFORMER_REVISION_NOT_FOUND",
                format!("{error:#}"),
            )
        }
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "TRANSFORMER_REVISION_VALIDATION_FAILED",
                format!("{error:#}"),
            )
        }
    }
    match tokio::fs::read(&path).await {
        Ok(bytes) => {
            let mut response = Response::new(Body::from(bytes));
            *response.status_mut() = StatusCode::OK;
            response.headers_mut().insert(
                axum::http::header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            response.headers_mut().insert(
                axum::http::header::CONTENT_DISPOSITION,
                HeaderValue::from_str(&format!(
                    "attachment; filename={model_id}-{job_id}.safetensors"
                ))
                .unwrap(),
            );
            response.headers_mut().insert(
                axum::http::header::CACHE_CONTROL,
                HeaderValue::from_static("no-store"),
            );
            response
        }
        Err(error) => api_error(
            StatusCode::NOT_FOUND,
            "TRANSFORMER_REVISION_READ_FAILED",
            format!("{error:#}"),
        ),
    }
}

async fn transformer_architecture(
) -> std::result::Result<Json<generator_architecture::ArchitectureReport>, Response> {
    generator_architecture::architecture_report()
        .map(Json)
        .map_err(|error| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "ARCHITECTURE_CONFIG_INVALID",
                error.to_string(),
            )
        })
}

async fn model_types() -> Json<Vec<model_registry::ModelTypeInfo>> {
    Json(ModelRegistry::default().list())
}
async fn create_training_session(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<CreateTrainingSessionRequest>, JsonRejection>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let Json(request) = match payload {
        Ok(value) => value,
        Err(error) => {
            return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", format!("{error}"))
        }
    };
    if let Err(error) = s.registry.resolve(request.model_type) {
        return api_error(StatusCode::NOT_IMPLEMENTED, "MODEL_TYPE_UNAVAILABLE", error);
    }
    let runtime = match s.runtimes.resolve(request.model_type) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::NOT_IMPLEMENTED,
                "MODEL_RUNTIME_UNAVAILABLE",
                format!("{error:#}"),
            )
        }
    };
    if let Err(error) = runtime.validate_preprocessing(&request.preprocessing) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_PREPROCESSING",
            format!("{error:#}"),
        );
    }
    let session_id = format!(
        "train-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    );
    let active_model_id = s.active_model_id.read().await.clone();
    s.training_sessions.write().await.insert(
        session_id.clone(),
        TrainingSession {
            model_type: request.model_type,
            preprocessing: request.preprocessing.clone(),
            active_model_id,
        },
    );
    (
        StatusCode::CREATED,
        Json(serde_json::json!({
            "training_session_id": session_id,
            "model_type": request.model_type.as_str(),
            "preprocessing": request.preprocessing
        })),
    )
        .into_response()
}

async fn health(State(_s): State<AppState>) -> Json<serde_json::Value> {
    // Health describes service readiness, not the revision of the legacy
    // in-memory Spectral model. Model state belongs to /models.
    Json(serde_json::json!({
        "ok": true,
        "status": "ok",
        "build": std::env::var("BUILD_NUMBER").unwrap_or_else(|_| "dev".to_owned()),
        "cuda_device": "CUDA device 0",
        "cuda_required": true
    }))
}

fn model_artifact(model: &Model, model_id: &str) -> Result<ModelArtifact> {
    Ok(ModelArtifact {
        format_version: CURRENT_FORMAT_VERSION,
        // The default ID is used for the initial training slot; named snapshots receive unique IDs.
        model_id: model_id.into(),
        model_type: ModelType::Spectral,
        name: "Spectral model".into(),
        created_at: None,
        training: TrainingMetadata {
            sample_rate: Some(22050),
            fft_size: Some(((model.bins - 1) * 2) as u32),
            hop_size: Some(((model.bins - 1) / 2) as u32),
            dataset_description: None,
            parameters: Default::default(),
        },
        weights: serde_json::to_value(model)?,
    })
}

fn decode_model_file(bytes: &[u8], registry: &ModelRegistry) -> Result<Model> {
    let value: serde_json::Value = serde_json::from_slice(bytes)?;
    let model = if value.get("format_version").is_some() {
        let artifact: ModelArtifact = serde_json::from_value(value)?;
        registry
            .validate_artifact(&artifact)
            .map_err(|e| anyhow!(e))?;
        if artifact.model_type != ModelType::Spectral {
            return Err(anyhow!(
                "This backend cannot load model type '{}'.",
                artifact.model_type.as_str()
            ));
        }
        serde_json::from_value(artifact.weights)?
    } else {
        // Backward compatibility for existing unwrapped spectral JSON files.
        serde_json::from_value(value)?
    };

    if !valid_spectral_model(&model) {
        return Err(anyhow!(
            "Spectral model weights have invalid dimensions or non-finite values."
        ));
    }
    Ok(model)
}

async fn model_artifact_get(State(s): State<AppState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let model = s.model.read().await.clone();
    let active_id = s.active_model_id.read().await.clone();
    let artifact = match s.library.contains(&active_id) {
        Ok(true) => s
            .library
            .get(&active_id, &s.registry)
            .and_then(|mut artifact| {
                artifact.weights = serde_json::to_value(&model)?;
                Ok(artifact)
            }),
        Ok(false) => model_artifact(&model, &active_id),
        Err(error) => Err(error),
    };
    match artifact {
        Ok(artifact) => Json(artifact).into_response(),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "MODEL_SERIALIZATION_FAILED",
            format!("{error:#}"),
        ),
    }
}

fn valid_spectral_model(model: &Model) -> bool {
    model.bins >= 2
        && model.bins <= 2049
        && model.mean.len() == model.bins
        && model.transitions.len() <= 8192
        && model.mean.iter().all(|v| v.is_finite())
        && model
            .transitions
            .iter()
            .all(|row| row.len() == model.bins && row.iter().all(|v| v.is_finite()))
}

async fn model_get(State(s): State<AppState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }

    Json(s.model.read().await.clone()).into_response()
}

async fn persist_model(state: &AppState, model: &Model) -> Result<()> {
    if let Some(parent) = state.path.parent() {
        fs::create_dir_all(parent)?;
    }

    let active_id = state.active_model_id.read().await.clone();
    let mut artifact = if state.library.contains(&active_id)? {
        state.library.get(&active_id, &state.registry)?
    } else {
        model_artifact(model, &active_id)?
    };
    artifact.weights = serde_json::to_value(model)?;
    state
        .registry
        .validate_artifact(&artifact)
        .map_err(|e| anyhow!(e))?;
    let data = serde_json::to_vec_pretty(&artifact)?;

    let temp = state.path.with_extension("json.tmp");

    fs::write(&temp, &data)?;
    fs::rename(&temp, &state.path)?;
    state.library.save_or_update(&artifact, &state.registry)?;

    Ok(())
}

async fn model_post(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<Model>, JsonRejection>,
) -> Response {
    let Json(uploaded) = match payload {
        Ok(payload) => payload,
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "INVALID_JSON",
                format!("Invalid JSON request body: {error}"),
            )
        }
    };

    if !authorized(&headers, &s.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    if !valid_spectral_model(&uploaded) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_MODEL",
            "Invalid model file",
        );
    }

    if let Err(e) = persist_model(&s, &uploaded).await {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "MODEL_PERSISTENCE_FAILED",
            format!("Could not persist model: {e:#}"),
        );
    }

    let version = uploaded.version;
    let frames = uploaded.frames_learned;

    *s.model.write().await = uploaded;

    Json(serde_json::json!({
        "ok": true,
        "version": version,
        "frames_learned": frames
    }))
    .into_response()
}

async fn models_snapshot(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<CreateModelRequest>, JsonRejection>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let Json(req) = match payload {
        Ok(value) => value,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", format!("{e}")),
    };
    if *s.active_model_id.read().await == req.model_id {
        return api_error(
            StatusCode::CONFLICT,
            "MODEL_ID_IS_ACTIVE",
            "Choose a new ID for the snapshot.",
        );
    }
    if req.name.trim().is_empty() || req.name.len() > 160 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_MODEL_NAME",
            "Model name must contain 1..160 characters.",
        );
    }
    let model = s.model.read().await.clone();
    if model.frames_learned == 0 {
        return api_error(
            StatusCode::CONFLICT,
            "MODEL_NOT_TRAINED",
            "Train a model before saving a library snapshot.",
        );
    }
    let mut artifact = match model_artifact(&model, &req.model_id) {
        Ok(value) => value,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "INVALID_MODEL_ID",
                format!("{e:#}"),
            )
        }
    };
    artifact.name = req.name.trim().to_owned();
    artifact.created_at = Some(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
            .to_string(),
    );
    match s.library.import_new(&artifact, &s.registry) {
        Ok(()) => (
            StatusCode::CREATED,
            Json(serde_json::json!({"ok":true,"model_id":artifact.model_id,"name":artifact.name})),
        )
            .into_response(),
        Err(e) if format!("{e:#}").contains("already exists") => {
            api_error(StatusCode::CONFLICT, "MODEL_ID_EXISTS", format!("{e:#}"))
        }
        Err(e) => api_error(
            StatusCode::BAD_REQUEST,
            "MODEL_SNAPSHOT_FAILED",
            format!("{e:#}"),
        ),
    }
}

async fn models_list(State(s): State<AppState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let root = s.dataset_dir.join("models").join("transformer");
    let active_id = s.active_model_id.read().await.clone();
    let frames_learned = s.model.read().await.frames_learned;
    match tokio::task::spawn_blocking(move || -> Result<Vec<serde_json::Value>> {
        let mut models = spectral_entries(s.library.list(&s.registry)?, &active_id, frames_learned);
        for entry in fs::read_dir(&root).into_iter().flatten() {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let model_id = entry.file_name().to_string_lossy().into_owned();
            let artifact = entry.path().join("weights.safetensors");
            let manifest = match neural_artifact::validate(&artifact, Some(&model_id)) {
                Ok(value) => value,
                Err(_) => continue,
            };
            let revisions = entry.path().join("revisions");
            let trained = revisions.is_dir()
                && fs::read_dir(&revisions)
                    .map(|items| {
                        items
                            .filter_map(Result::ok)
                            .any(|item| item.path().join("weights.safetensors").is_file())
                    })
                    .unwrap_or(false);
            models.push(serde_json::json!({
                "model_id": manifest.model_id,
                "type": "transformer",
                "name": "Transformer",
                "created_at": null,
                "trained": trained,
                "parameter_count": manifest.parameter_count,
                "training": {
                    "sample_rate": manifest.config.sample_rate,
                    "codec_id": manifest.codec_id,
                    "architecture_id": manifest.architecture_id,
                    "layers": manifest.config.layers,
                    "hidden_size": manifest.config.hidden_size,
                    "attention_heads": manifest.config.attention_heads,
                    "feed_forward_size": manifest.config.feed_forward_size
                }
            }));
        }
        models.sort_by(|a, b| {
            (a["type"].as_str(), a["model_id"].as_str())
                .cmp(&(b["type"].as_str(), b["model_id"].as_str()))
        });
        Ok(models)
    })
    .await
    {
        Ok(Ok(models)) => Json(models).into_response(),
        Ok(Err(error)) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "TRANSFORMER_LIBRARY_READ_FAILED",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "TRANSFORMER_LIBRARY_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

/// The Spectral models a client can generate from: the one in memory,
/// then the stored ones.
fn spectral_entries(
    stored: Vec<ModelArtifact>,
    active_id: &str,
    frames_learned: usize,
) -> Vec<serde_json::Value> {
    let entry = |id: &str, name: &str, trained: bool| {
        serde_json::json!({
            "model_id": id, "type": "spectral", "name": name,
            "trained": trained, "active": id == active_id,
        })
    };
    let mut models = vec![entry(
        active_id,
        "Spectral model (active)",
        frames_learned > 0,
    )];
    models.extend(
        stored
            .iter()
            .filter(|a| a.model_type == ModelType::Spectral && a.model_id != active_id)
            .map(|a| entry(&a.model_id, &a.name, true)),
    );
    models
}

async fn models_import(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<ModelArtifact>, JsonRejection>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let Json(artifact) = match payload {
        Ok(value) => value,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", format!("{e}")),
    };
    if let Err(e) = s.registry.validate_artifact(&artifact) {
        return api_error(StatusCode::BAD_REQUEST, "INVALID_MODEL_ARTIFACT", e);
    }
    if *s.active_model_id.read().await == artifact.model_id {
        return api_error(
            StatusCode::CONFLICT,
            "MODEL_ID_IS_ACTIVE",
            "Import with a new model ID; the active model identity cannot be replaced by import.",
        );
    }
    let runtime = match s.runtimes.resolve(artifact.model_type) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::NOT_IMPLEMENTED,
                "MODEL_RUNTIME_UNAVAILABLE",
                format!("{error:#}"),
            )
        }
    };
    if let Err(error) = runtime.validate_weights(&artifact.weights) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_MODEL_WEIGHTS",
            format!("{error:#}"),
        );
    }
    match s.library.import_new(&artifact, &s.registry) {
        Ok(()) => (
            StatusCode::CREATED,
            Json(serde_json::json!({"ok":true,"model_id":artifact.model_id})),
        )
            .into_response(),
        Err(e) if format!("{e:#}").contains("already exists") => {
            api_error(StatusCode::CONFLICT, "MODEL_ID_EXISTS", format!("{e:#}"))
        }
        Err(e) => api_error(
            StatusCode::BAD_REQUEST,
            "MODEL_IMPORT_FAILED",
            format!("{e:#}"),
        ),
    }
}

async fn models_get(
    State(s): State<AppState>,
    headers: HeaderMap,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    match s.library.get(&id, &s.registry) {
        Ok(a) => Json(a).into_response(),
        Err(e) => api_error(StatusCode::NOT_FOUND, "MODEL_NOT_FOUND", format!("{e:#}")),
    }
}

async fn models_activate(
    State(s): State<AppState>,
    headers: HeaderMap,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    let artifact = match s.library.get(&id, &s.registry) {
        Ok(a) => a,
        Err(e) => return api_error(StatusCode::NOT_FOUND, "MODEL_NOT_FOUND", format!("{e:#}")),
    };
    if artifact.model_type != ModelType::Spectral {
        return api_error(
            StatusCode::NOT_IMPLEMENTED,
            "MODEL_TYPE_UNAVAILABLE",
            "This model type cannot yet be activated by this backend.",
        );
    }
    let model: Model = match serde_json::from_value(artifact.weights) {
        Ok(m) if valid_spectral_model(&m) => m,
        _ => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "INVALID_MODEL_WEIGHTS",
                "Spectral model weights are invalid.",
            )
        }
    };
    let previous_model = s.model.read().await.clone();
    let previous_id = s.active_model_id.read().await.clone();
    *s.model.write().await = model.clone();
    *s.active_model_id.write().await = id.clone();
    if let Err(e) = persist_model(&s, &model).await {
        *s.model.write().await = previous_model;
        *s.active_model_id.write().await = previous_id;
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "MODEL_PERSISTENCE_FAILED",
            format!("{e:#}"),
        );
    }
    Json(serde_json::json!({"ok":true,"active_model_id":id})).into_response()
}

async fn models_delete(
    State(s): State<AppState>,
    headers: HeaderMap,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "UNAUTHORIZED",
            "Missing or invalid bearer token",
        );
    }
    if *s.active_model_id.read().await == id {
        return api_error(
            StatusCode::CONFLICT,
            "MODEL_IS_ACTIVE",
            "Activate another model before deleting the active model.",
        );
    }
    match s.library.delete(&id) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => api_error(StatusCode::NOT_FOUND, "MODEL_NOT_FOUND", format!("{e:#}")),
    }
}

async fn train(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<TrainRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "INVALID_JSON",
                format!("Invalid JSON request body: {error}"),
            )
        }
    };

    if !authorized(&headers, &s.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    if let Err(error) = s.registry.resolve(req.model_type) {
        return api_error(StatusCode::NOT_IMPLEMENTED, "MODEL_TYPE_UNAVAILABLE", error);
    }
    let active_id = s.active_model_id.read().await.clone();
    let session = match s
        .training_sessions
        .read()
        .await
        .get(&req.training_session_id)
        .cloned()
    {
        Some(value) => value,
        None => {
            return api_error(
                StatusCode::NOT_FOUND,
                "TRAINING_SESSION_NOT_FOUND",
                "Create a training session before sending batches.",
            )
        }
    };
    if session.model_type != req.model_type || session.active_model_id != active_id {
        return api_error(StatusCode::CONFLICT, "TRAINING_SESSION_MISMATCH", "The training session does not match the requested model type or currently active model.");
    }
    let runtime = match s.runtimes.resolve(req.model_type) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::NOT_IMPLEMENTED,
                "MODEL_RUNTIME_UNAVAILABLE",
                format!("{error:#}"),
            )
        }
    };
    let input = match (req.input, req.frames) {
        (Some(input), _) => input,
        (None, Some(frames)) => match serde_json::to_value(frames) {
            Ok(value) => value,
            Err(error) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "INVALID_TRAINING_INPUT",
                    format!("{error:#}"),
                )
            }
        },
        (None, None) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "MISSING_TRAINING_INPUT",
                "Provide a model-specific 'input' payload or legacy 'frames' array.",
            )
        }
    };
    let training_items = match runtime.validate_training_input(&input, &session.preprocessing) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "INVALID_TRAINING_INPUT",
                format!("{error:#}"),
            )
        }
    };

    let mut model = s.model.write().await;

    // Model-specific payload decoding and any architecture-dependent reset
    // are owned by the selected runtime, not by this HTTP handler.
    let mut weights = match serde_json::to_value(&*model) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "MODEL_SERIALIZATION_FAILED",
                format!("{error:#}"),
            )
        }
    };
    let Some(_gpu) = transformer::GpuLease::acquire() else {
        return api_error(
            StatusCode::CONFLICT,
            "GPU_BUSY",
            "The GPU is busy with another job or check.",
        );
    };
    if let Err(error) = runtime.train(&s.gpu, &mut weights, &input) {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "MODEL_TRAINING_FAILED",
            format!("{} training failed: {error:#}", req.model_type.as_str()),
        );
    }
    *model = match serde_json::from_value(weights) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "MODEL_DESERIALIZATION_FAILED",
                format!("{error:#}"),
            )
        }
    };

    let version = model.version;
    let frames_learned = training_items;

    if let Err(e) = persist_model(&s, &model).await {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "MODEL_PERSISTENCE_FAILED",
            format!("Model persistence failed: {e:#}"),
        );
    }

    Json(serde_json::json!({
        "ok": true,
        "version": version,
        "frames_learned": frames_learned,
        "metadata_files": req.metadata.len(),
        "device": "CUDA"
    }))
    .into_response()
}

fn write_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let mut cursor = std::io::Cursor::new(Vec::new());

    {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };

        let mut writer = hound::WavWriter::new(&mut cursor, spec)?;

        for x in samples {
            let v = (x.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            writer.write_sample(v)?;
        }

        writer.finalize()?;
    }

    Ok(cursor.into_inner())
}

async fn generate(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<GenerateRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "INVALID_JSON",
                format!("Invalid JSON request body: {error}"),
            )
        }
    };

    if !authorized(&headers, &s.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let active_id = s.active_model_id.read().await.clone();
    let (model_type, weights) = if req.model_id == active_id {
        let model = s.model.read().await.clone();
        (
            ModelType::Spectral,
            match serde_json::to_value(model) {
                Ok(value) => value,
                Err(error) => {
                    return api_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "MODEL_SERIALIZATION_FAILED",
                        format!("{error:#}"),
                    )
                }
            },
        )
    } else {
        let artifact = match s.library.get(&req.model_id, &s.registry) {
            Ok(value) => value,
            Err(error) => {
                return api_error(
                    StatusCode::NOT_FOUND,
                    "MODEL_NOT_FOUND",
                    format!("{error:#}"),
                )
            }
        };
        (artifact.model_type, artifact.weights)
    };

    let runtime = match s.runtimes.resolve(model_type) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::NOT_IMPLEMENTED,
                "MODEL_RUNTIME_UNAVAILABLE",
                format!("{error:#}"),
            )
        }
    };
    if let Err(error) = runtime.validate_weights(&weights) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_MODEL_WEIGHTS",
            format!("{error:#}"),
        );
    }

    let seconds = req.seconds.unwrap_or(12.0).clamp(2.0, 600.0);
    let temperature = req.temperature.unwrap_or(0.8).clamp(0.1, 2.0);

    let Some(_gpu) = transformer::GpuLease::acquire() else {
        return api_error(
            StatusCode::CONFLICT,
            "GPU_BUSY",
            "The GPU is busy with another job or check.",
        );
    };
    let audio = match runtime.generate(&s.gpu, &weights, seconds, temperature) {
        Ok(audio) => audio,
        Err(e) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "MODEL_GENERATION_FAILED",
                format!("{} generation failed: {e:#}", model_type.as_str()),
            );
        }
    };

    let wav = match write_wav(&audio, runtime.sample_rate()) {
        Ok(wav) => wav,
        Err(e) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "WAV_ENCODING_FAILED",
                format!("WAV encoding failed: {e:#}"),
            )
        }
    };

    (
        [
            (axum::http::header::CONTENT_TYPE, "audio/wav"),
            (
                axum::http::header::CONTENT_DISPOSITION,
                "inline; filename=generated.wav",
            ),
        ],
        wav,
    )
        .into_response()
}

/// The origin of `ALLOWED_ORIGIN`, so that a page address works too: browsers
/// send scheme, host and port only.
fn origin_of(address: &str) -> Result<String> {
    let address = address.trim();
    let (scheme, rest) = address
        .split_once("://")
        .filter(|(scheme, _)| matches!(*scheme, "http" | "https"))
        .ok_or_else(|| anyhow!("ALLOWED_ORIGIN must start with http:// or https://"))?;
    let host = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if host.is_empty() || host.contains(['@', '*', ' ']) {
        return Err(anyhow!("ALLOWED_ORIGIN names no host."));
    }
    Ok(format!("{scheme}://{}", host.to_ascii_lowercase()))
}

#[cfg(test)]
mod origin_tests {
    use super::origin_of;

    #[test]
    fn keeps_scheme_host_and_port_only() {
        assert_eq!(
            origin_of("https://Someone.github.io/app/").unwrap(),
            "https://someone.github.io"
        );
        assert_eq!(
            origin_of("http://localhost:8000").unwrap(),
            "http://localhost:8000"
        );
        for refused in [
            "*",
            "someone.github.io",
            "https://",
            "https://*.github.io",
            "https://a@b",
        ] {
            assert!(origin_of(refused).is_err(), "{refused}");
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    // A file tool: needs neither a token nor a GPU.
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments.first().is_some_and(|first| first == "add-model") {
        println!("{}", model_publish::run(&arguments[1..])?);
        return Ok(());
    }

    let token = require_api_token(std::env::var("API_TOKEN").ok())?;

    // CUDA initialization is deliberately performed before starting HTTP.
    // No CPU fallback is permitted.
    let gpu = Arc::new(GpuEngine::new().map_err(|e| anyhow!("GPU initialization failed: {e:#}"))?);

    println!("CUDA initialized. GPU-only computation enabled.");

    let data_dir = std::env::var("DATA_DIR").unwrap_or_else(|_| "/app/data".into());

    let path = PathBuf::from(&data_dir).join("model.json");

    let (model, active_model_id) = match fs::read(&path) {
        Ok(bytes) => {
            let id = serde_json::from_slice::<serde_json::Value>(&bytes)
                .ok()
                .and_then(|value| {
                    value
                        .get("model_id")
                        .and_then(|v| v.as_str())
                        .map(str::to_owned)
                })
                .filter(|value| !value.trim().is_empty())
                .unwrap_or_else(|| "spectral-default".into());
            let model = decode_model_file(&bytes, &ModelRegistry::default())
                .map_err(|e| anyhow!("Could not parse model file {}: {:#}", path.display(), e))?;
            (model, id)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            (Model::default(), "spectral-default".into())
        }
        Err(error) => {
            return Err(anyhow!(
                "Could not read model file {}: {}",
                path.display(),
                error
            ))
        }
    };

    dataset_ingest::purge_unowned_data(&PathBuf::from(&data_dir).join("datasets"))
        .map_err(|e| anyhow!("Could not remove unowned dataset files: {e:#}"))?;

    let state = AppState {
        model: Arc::new(RwLock::new(model)),
        gpu,
        token,
        path,
        dataset_dir: PathBuf::from(&data_dir).join("datasets"),
        registry: Arc::new(ModelRegistry::default()),
        runtimes: Arc::new(ModelRuntimeRegistry::default()),
        library: ModelLibrary::new(&data_dir),
        active_model_id: Arc::new(RwLock::new(active_model_id)),
        training_sessions: Arc::new(RwLock::new(HashMap::new())),
        dataset_lock: Arc::new(RwLock::new(())),
    };

    if state.model.read().await.frames_learned > 0 {
        let loaded_model = state.model.read().await.clone();
        persist_model(&state, &loaded_model)
            .await
            .map_err(|e| anyhow!("Could not migrate active model into the model library: {e:#}"))?;
    }

    let allowed_origin = std::env::var("ALLOWED_ORIGIN")
        .map_err(|e| anyhow!("ALLOWED_ORIGIN must be configured: {e}"))?;

    let origin = HeaderValue::from_str(&origin_of(&allowed_origin)?)
        .map_err(|e| anyhow!("Invalid ALLOWED_ORIGIN: {e}"))?;

    let cors = CorsLayer::new()
        .allow_origin(origin)
        .allow_methods([
            axum::http::Method::GET,
            axum::http::Method::POST,
            axum::http::Method::PUT,
            axum::http::Method::DELETE,
        ])
        .allow_headers([
            axum::http::header::CONTENT_TYPE,
            axum::http::header::AUTHORIZATION,
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderName::from_static("upload-offset"),
        ]);

    let app = Router::new()
        .route("/health", get(health))
        .route("/model-types", get(model_types))
        .merge(transformer::routes())
        .merge(gpu_check::routes())
        .merge(generation::routes())
        .route("/models/:id/download", get(download_transformer_model))
        .route(
            "/models/transformer/architecture",
            get(transformer_architecture),
        )
        .route(
            "/models/transformer/import/:model_id",
            post(import_transformer_artifact),
        )
        .route(
            "/models/transformer/:model_id/artifact",
            get(validate_transformer_artifact),
        )
        .route(
            "/models/transformer/:model_id/revisions/:job_id/artifact",
            get(download_transformer_revision),
        )
        .route("/datasets/validate", post(validate_dataset_manifest))
        .route(
            "/datasets/:dataset_id/splits/assign",
            post(assign_dataset_splits),
        )
        .route(
            "/datasets/:dataset_id/metadata/parse-filenames",
            post(parse_dataset_filenames),
        )
        .route(
            "/datasets/:dataset_id",
            axum::routing::delete(delete_dataset),
        )
        .route("/datasets/:dataset_id/status", get(dataset_status))
        .route(
            "/datasets/:dataset_id/codec-evaluation/run",
            post(evaluate_dataset_codecs),
        )
        .route(
            "/datasets/:dataset_id/items/:item_id/availability",
            get(dataset_item_availability),
        )
        .route(
            "/datasets/:dataset_id/items/:item_id/uploads",
            post(create_dataset_upload),
        )
        .route(
            "/datasets/:dataset_id/items/:item_id/uploads/:upload_id",
            get(dataset_upload_progress),
        )
        .route(
            "/datasets/:dataset_id/items/:item_id/uploads/:upload_id/chunks",
            put(append_dataset_upload_chunk),
        )
        .route(
            "/datasets/:dataset_id/items/:item_id/uploads/:upload_id/complete",
            post(finalize_dataset_upload),
        )
        .route("/training-sessions", post(create_training_session))
        .route("/model", get(model_get).post(model_post))
        .route("/model/artifact", get(model_artifact_get))
        .route("/models", get(models_list).post(models_import))
        .route("/models/snapshot", post(models_snapshot))
        .route("/models/:id", get(models_get).delete(models_delete))
        .route("/models/:id/activate", post(models_activate))
        .route("/train", post(train))
        .route("/generate", post(generate))
        .layer(RequestBodyLimitLayer::new(512 * 1024 * 1024))
        .layer(cors)
        .with_state(state);

    let port = std::env::var("PORT").unwrap_or_else(|_| "8080".into());

    let listener = tokio::net::TcpListener::bind(format!("0.0.0.0:{port}"))
        .await
        .map_err(|e| anyhow!("Could not bind HTTP listener on port {port}: {e}"))?;

    println!("CUDA-only Fahrstuhlmusik Lab backend listening on {port}");

    axum::serve(listener, app)
        .await
        .map_err(|e| anyhow!("HTTP server failed: {e}"))?;

    Ok(())
}

#[cfg(test)]
mod auth_tests {
    use super::*;

    /// Generated per run, so no accepted token is written in the repository.
    fn test_token() -> String {
        let nanos = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        format!("{nanos:032x}")
    }

    fn headers(value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", value.parse().unwrap());
        headers
    }

    #[test]
    fn refuses_missing_or_short_tokens() {
        let token = test_token();
        assert!(require_api_token(None).is_err());
        assert!(require_api_token(Some(String::new())).is_err());
        assert!(require_api_token(Some(token[1..].into())).is_err());
        assert_eq!(require_api_token(Some(token.clone())).unwrap(), token);
    }

    #[test]
    fn refuses_published_tokens() {
        for token in PUBLISHED_API_TOKENS {
            assert!(require_api_token(Some(token.into())).is_err(), "{token}");
        }
    }

    #[test]
    fn accepts_only_the_matching_bearer_token() {
        let token = test_token();
        assert!(authorized(&headers(&format!("Bearer {token}")), &token));
        assert!(!authorized(&HeaderMap::new(), &token));
        assert!(!authorized(&headers(&token), &token));
        assert!(!authorized(&headers(&format!("bearer {token}")), &token));
        assert!(!authorized(&headers(&format!("Bearer {token}x")), &token));
        assert!(!authorized(
            &headers(&format!("Bearer {}", &token[1..])),
            &token
        ));
    }
}

#[cfg(test)]
mod model_runtime_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn runtime_registry_exposes_every_executable_model_type() {
        let runtimes = ModelRuntimeRegistry::default();
        assert!(runtimes.supports(ModelType::Spectral));
        assert!(!runtimes.supports(ModelType::Transformer));
        assert_eq!(
            runtimes.resolve(ModelType::Spectral).unwrap().sample_rate(),
            22050
        );
        assert!(runtimes.resolve(ModelType::Transformer).is_err());
    }

    #[test]
    fn spectral_runtime_validates_opaque_weight_payloads() {
        let runtime = SpectralRuntime;
        let valid = json!({
            "version": 0, "bins": 3, "mean": [0.0, 0.1, 0.2],
            "transitions": [], "frames_learned": 0
        });
        assert!(runtime.validate_weights(&valid).is_ok());
        assert!(runtime
            .validate_weights(&json!({"unexpected": true}))
            .is_err());

        let preprocessing = json!({
            "sample_rate": 22050, "fft_size": 256, "hop_size": 64, "max_frequency": 4000
        });
        assert!(runtime.validate_preprocessing(&preprocessing).is_ok());
        let frames = json!([vec![0.0; 129], vec![0.1; 129]]);
        assert_eq!(
            runtime
                .validate_training_input(&frames, &preprocessing)
                .unwrap(),
            2
        );
        let invalid = json!([vec![0.0; 128], vec![0.1; 128]]);
        assert!(runtime
            .validate_training_input(&invalid, &preprocessing)
            .is_err());
    }
}

#[cfg(test)]
mod preprocessing_config_tests {
    use super::PreprocessingConfig;

    fn config() -> PreprocessingConfig {
        PreprocessingConfig {
            sample_rate: 22050,
            fft_size: 1024,
            hop_size: 256,
            max_frequency: 4000,
        }
    }

    #[test]
    fn accepts_supported_spectral_preprocessing() {
        assert!(config().validate().is_ok());
    }

    #[test]
    fn rejects_sample_rates_the_synthesis_kernel_cannot_emit() {
        let mut value = config();
        value.sample_rate = 44100;
        assert!(value.validate().is_err());
    }

    #[test]
    fn rejects_non_power_of_two_fft_sizes() {
        let mut value = config();
        value.fft_size = 1000;
        value.hop_size = 250;
        assert!(value.validate().is_err());
    }

    #[test]
    fn rejects_hop_sizes_not_supported_by_the_kernel() {
        let mut value = config();
        value.hop_size = 512;
        assert!(value.validate().is_err());
    }

    #[test]
    fn rejects_frequency_limits_above_nyquist() {
        let mut value = config();
        value.max_frequency = 11026;
        assert!(value.validate().is_err());
    }
}
