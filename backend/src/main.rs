mod model_registry;

use anyhow::{anyhow, Result};
use model_registry::{ModelArtifact, ModelRegistry, ModelType, TrainingMetadata, CURRENT_FORMAT_VERSION};
use axum::{
    extract::{rejection::JsonRejection, State},
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json,
    Router,
};
use cudarc::{
    driver::{CudaContext, CudaFunction, LaunchConfig, PushKernelArg},
    nvrtc::compile_ptx,
};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::PathBuf,
    sync::Arc,
};
use tokio::sync::RwLock;
use tower_http::{
    cors::{CorsLayer},
    limit::RequestBodyLimitLayer,
};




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
    ).into_response()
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

#[derive(Deserialize)]
struct TrainRequest {
    frames: Vec<Vec<f32>>,
    metadata: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct GenerateRequest {
    seconds: Option<f32>,
    temperature: Option<f32>,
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
        let context = CudaContext::new(0)
            .map_err(|e| anyhow!("CUDA initialization failed: {e}"))?;

        let ptx = compile_ptx(include_str!("kernels.cu"))
            .map_err(|e| anyhow!("NVRTC compilation failed: {e}"))?;

        let module = context.load_module(ptx)?;

        let train_mean = module.load_function("train_mean")?;
        let train_transitions =
            module.load_function("train_transitions")?;

        let generate_spectra =
            module.load_function("generate_spectra")?;

        let synthesize_audio =
            module.load_function("synthesize_audio")?;

        Ok(Self {
            context,
            _module: module,
            train_mean,
            train_transitions,
            generate_spectra,
            synthesize_audio,
        })
    }

    fn train(
        &self,
        model: &mut Model,
        frames: &[Vec<f32>],
    ) -> Result<()> {
        let bins = model.bins;

        let frame_count = frames.len();

        let flat: Vec<f32> = frames
            .iter()
            .flat_map(|f| f.iter().copied())
            .collect();

        let frame_count_i = frame_count as i32;
        let bins_i = bins as i32;
        let old_count = model.frames_learned as i32;

        let stride = (frame_count / 4096).max(1);

        let pair_count = if model.transitions.len() >= 8192 {
            0
        } else {
            ((frame_count - 1 + stride - 1) / stride)
                .min(8192 - model.transitions.len())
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

            let mut transitions_dev =
                stream.alloc_zeros::<f32>(pair_count * bins)?;

            let mut builder =
                stream.launch_builder(&self.train_transitions);

            builder.arg(&mut transitions_dev);
            builder.arg(&frames_dev);
            builder.arg(&frame_count_i);
            builder.arg(&bins_i);
            builder.arg(&stride_i);
            builder.arg(&pair_count_i);

            unsafe {
                builder.launch(
                    LaunchConfig::for_num_elems(pair_count as u32)
                )?;
            }

            // Only transfer the completed model representation back.
            let new_transitions: Vec<f32> =
                stream.clone_dtoh(&transitions_dev)?;

            for row in new_transitions.chunks_exact(bins) {
                model.transitions.push(row.to_vec());
            }
        }

        model.mean = stream.clone_dtoh(&mean_dev)?;

        model.frames_learned += frame_count;
        model.version += 1;

        Ok(())
    }

    fn generate(
        &self,
        model: &Model,
        seconds: f32,
        temperature: f32,
    ) -> Result<Vec<f32>> {
        let bins = model.bins;

        let nfft = (bins - 1) * 2;
        let hop = nfft / 4;

        let frame_count = (
            (seconds * 22050.0) as usize / hop
        ).clamp(8, 12000);

        let total_samples = frame_count * hop + nfft;

        let bins_i = bins as i32;
        let frames_i = frame_count as i32;
        let nfft_i = nfft as i32;
        let hop_i = hop as i32;
        let transitions_i = model.transitions.len() as i32;

        let stream = self.context.default_stream();

        let mean_dev = stream.clone_htod(&model.mean)?;

        let transitions_flat: Vec<f32> =
            if model.transitions.is_empty() {
                vec![0.0]
            } else {
                model.transitions.iter()
                    .flat_map(|row| row.iter().copied())
                    .collect()
            };

        let transitions_dev =
            stream.clone_htod(&transitions_flat)?;

        // All generated spectral coefficients are calculated on CUDA.
        let mut spectra_dev =
            stream.alloc_zeros::<f32>(frame_count * bins)?;

        let mut builder =
            stream.launch_builder(&self.generate_spectra);

        builder.arg(&mut spectra_dev);
        builder.arg(&mean_dev);
        builder.arg(&transitions_dev);
        builder.arg(&bins_i);
        builder.arg(&frames_i);
        builder.arg(&transitions_i);
        builder.arg(&temperature);

        unsafe {
            builder.launch(
                LaunchConfig::for_num_elems(
                    (frame_count * bins) as u32
                )
            )?;
        }

        // Inverse spectral reconstruction and overlap-add on CUDA.
        let mut audio_dev =
            stream.alloc_zeros::<f32>(total_samples)?;

        let samples_i = total_samples as i32;

        let mut builder =
            stream.launch_builder(&self.synthesize_audio);

        builder.arg(&mut audio_dev);
        builder.arg(&spectra_dev);
        builder.arg(&bins_i);
        builder.arg(&frames_i);
        builder.arg(&nfft_i);
        builder.arg(&hop_i);

        unsafe {
            builder.launch(
                LaunchConfig::for_num_elems(samples_i as u32)
            )?;
        }

        // Transfer final PCM to the CPU only for WAV serialization.
        Ok(stream.clone_dtoh(&audio_dev)?)
    }
}

#[derive(Clone)]
struct AppState {
    model: Arc<RwLock<Model>>,
    gpu: Arc<GpuEngine>,
    token: Option<String>,
    path: PathBuf,
    registry: Arc<ModelRegistry>,
}

fn authorized(headers: &HeaderMap, token: &Option<String>) -> bool {
    match token {
        None => true,
        Some(t) => headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .map(|v| v == format!("Bearer {t}"))
            .unwrap_or(false),
    }
}

async fn model_types() -> Json<Vec<model_registry::ModelTypeInfo>> {
    Json(ModelRegistry::default().list())
}

async fn health(State(s): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "ok": true,
        "cuda_device": "CUDA device 0",
        "cuda_required": true,
        "model_version": s.model.read().await.version
    }))
}

fn model_artifact(model: &Model) -> Result<ModelArtifact> {
    Ok(ModelArtifact {
        format_version: CURRENT_FORMAT_VERSION,
        // The current application still has a single active spectral slot.
        // Step 2 replaces this stable compatibility ID with library-managed IDs.
        model_id: "spectral-analysis-default".into(),
        model_type: ModelType::SpectralAnalysis,
        name: "Spectral Analysis".into(),
        created_at: None,
        training: TrainingMetadata::default(),
        weights: serde_json::to_value(model)?,
    })
}

fn decode_model_file(bytes: &[u8], registry: &ModelRegistry) -> Result<Model> {
    let value: serde_json::Value = serde_json::from_slice(bytes)?;
    if value.get("format_version").is_some() {
        let artifact: ModelArtifact = serde_json::from_value(value)?;
        registry.validate_artifact(&artifact).map_err(|e| anyhow!(e))?;
        if artifact.model_type != ModelType::SpectralAnalysis {
            return Err(anyhow!("This backend cannot load model type '{}'.", artifact.model_type.as_str()));
        }
        Ok(serde_json::from_value(artifact.weights)?)
    } else {
        // Backward compatibility for existing unwrapped spectral JSON files.
        Ok(serde_json::from_value(value)?)
    }
}

async fn model_artifact_get(State(s): State<AppState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(StatusCode::UNAUTHORIZED, "UNAUTHORIZED", "Missing or invalid bearer token");
    }
    let model = s.model.read().await;
    match model_artifact(&model) {
        Ok(artifact) => Json(artifact).into_response(),
        Err(error) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "MODEL_SERIALIZATION_FAILED", format!("{error:#}")),
    }
}

async fn model_artifact_post(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<ModelArtifact>, JsonRejection>,
) -> Response {
    let Json(artifact) = match payload {
        Ok(payload) => payload,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", format!("Invalid model artifact: {error}")),
    };
    if !authorized(&headers, &s.token) {
        return api_error(StatusCode::UNAUTHORIZED, "UNAUTHORIZED", "Missing or invalid bearer token");
    }
    if let Err(error) = s.registry.validate_artifact(&artifact) {
        return api_error(StatusCode::BAD_REQUEST, "INVALID_MODEL_ARTIFACT", error);
    }
    if artifact.model_type != ModelType::SpectralAnalysis {
        return api_error(StatusCode::NOT_IMPLEMENTED, "MODEL_TYPE_UNAVAILABLE", "This backend currently supports importing Spectral Analysis artifacts only.");
    }
    let uploaded: Model = match serde_json::from_value(artifact.weights.clone()) {
        Ok(model) => model,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, "INVALID_MODEL_WEIGHTS", format!("Invalid Spectral Analysis weights: {error}")),
    };
    if !valid_spectral_model(&uploaded) {
        return api_error(StatusCode::BAD_REQUEST, "INVALID_MODEL_WEIGHTS", "Spectral Analysis weight dimensions or values are invalid.");
    }
    if let Err(error) = persist_model(&s, &uploaded).await {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "MODEL_PERSISTENCE_FAILED", format!("{error:#}"));
    }
    let version = uploaded.version;
    let frames = uploaded.frames_learned;
    *s.model.write().await = uploaded;
    Json(serde_json::json!({"ok": true, "type": "spectral_analysis", "version": version, "frames_learned": frames})).into_response()
}

fn valid_spectral_model(model: &Model) -> bool {
    model.bins >= 2
        && model.bins <= 2049
        && model.mean.len() == model.bins
        && model.transitions.len() <= 8192
        && model.mean.iter().all(|v| v.is_finite())
        && model.transitions.iter().all(|row| row.len() == model.bins && row.iter().all(|v| v.is_finite()))
}

async fn model_get(
    State(s): State<AppState>,
    headers: HeaderMap,
) -> Response {
    if !authorized(&headers, &s.token) {
        return api_error(StatusCode::UNAUTHORIZED, "UNAUTHORIZED", "Missing or invalid bearer token");
    }

    Json(s.model.read().await.clone()).into_response()
}

async fn persist_model(state: &AppState, model: &Model) -> Result<()> {
    if let Some(parent) = state.path.parent() {
        fs::create_dir_all(parent)?;
    }

    let artifact = model_artifact(model)?;
    state.registry.validate_artifact(&artifact).map_err(|e| anyhow!(e))?;
    let data = serde_json::to_vec_pretty(&artifact)?;

    let temp = state.path.with_extension("json.tmp");

    fs::write(&temp, data)?;
    fs::rename(&temp, &state.path)?;

    Ok(())
}

async fn model_post(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<Model>, JsonRejection>,
) -> Response {
    let Json(uploaded) = match payload {
        Ok(payload) => payload,
        Err(error) => return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_JSON",
            format!("Invalid JSON request body: {error}"),
        ),
    };

    if !authorized(&headers, &s.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    if !valid_spectral_model(&uploaded) {
        return api_error(StatusCode::BAD_REQUEST, "INVALID_MODEL", "Invalid model file");
    }

    if let Err(e) = persist_model(&s, &uploaded).await {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "MODEL_PERSISTENCE_FAILED", format!("Could not persist model: {e:#}"));
    }

    let version = uploaded.version;
    let frames = uploaded.frames_learned;

    *s.model.write().await = uploaded;

    Json(serde_json::json!({
        "ok": true,
        "version": version,
        "frames_learned": frames
    })).into_response()
}

async fn train(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<TrainRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(error) => return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_JSON",
            format!("Invalid JSON request body: {error}"),
        ),
    };

    if !authorized(&headers, &s.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    if let Err(error) = s.registry.resolve(ModelType::SpectralAnalysis) {
        return api_error(StatusCode::NOT_IMPLEMENTED, "MODEL_TYPE_UNAVAILABLE", error);
    }

    if req.frames.len() < 2 || req.frames.len() > 50000 {
        return api_error(StatusCode::BAD_REQUEST, "INVALID_FRAME_COUNT", "Expected 2..50000 frames");
    }

    let bins = req.frames[0].len();

    if bins < 2
        || bins > 2049
        || req.frames.iter().any(|f| {
            f.len() != bins || f.iter().any(|x| !x.is_finite())
        })
    {
        return api_error(StatusCode::BAD_REQUEST, "INVALID_FRAMES", "Invalid spectral frame dimensions or values");
    }

    let mut model = s.model.write().await;

    if model.bins != bins {
        *model = Model {
            bins,
            mean: vec![0.0; bins],
            ..Model::default()
        };
    }

    // The actual numerical training runs exclusively on CUDA.
    if let Err(e) = s.gpu.train(&mut model, &req.frames) {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "CUDA_TRAINING_FAILED", format!("CUDA training failed: {e:#}"));
    }

    let version = model.version;
    let frames_learned = req.frames.len();

    if let Err(e) = persist_model(&s, &model).await {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "MODEL_PERSISTENCE_FAILED", format!("Model persistence failed: {e:#}"));
    }

    Json(serde_json::json!({
        "ok": true,
        "version": version,
        "frames_learned": frames_learned,
        "metadata_files": req.metadata.len(),
        "device": "CUDA"
    })).into_response()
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

        let mut writer =
            hound::WavWriter::new(&mut cursor, spec)?;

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
        Err(error) => return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_JSON",
            format!("Invalid JSON request body: {error}"),
        ),
    };

    if !authorized(&headers, &s.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    if let Err(error) = s.registry.resolve(ModelType::SpectralAnalysis) {
        return api_error(StatusCode::NOT_IMPLEMENTED, "MODEL_TYPE_UNAVAILABLE", error);
    }

    let model = s.model.read().await.clone();

    if model.frames_learned == 0 {
        return api_error(StatusCode::CONFLICT, "MODEL_NOT_TRAINED", "Train the model first");
    }

    let seconds = req.seconds.unwrap_or(12.0).clamp(2.0, 60.0);
    let temperature = req.temperature.unwrap_or(0.8).clamp(0.1, 2.0);

    let audio = match s.gpu.generate(&model, seconds, temperature) {
        Ok(audio) => audio,
        Err(e) => {
            return api_error(StatusCode::INTERNAL_SERVER_ERROR, "CUDA_GENERATION_FAILED", format!("CUDA generation failed: {e:#}"));
        }
    };

    let wav = match write_wav(&audio, 22050) {
        Ok(wav) => wav,
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "WAV_ENCODING_FAILED", format!("WAV encoding failed: {e:#}")),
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
    ).into_response()
}

#[tokio::main]
async fn main() -> Result<()> {
    // CUDA initialization is deliberately performed before starting HTTP.
    // No CPU fallback is permitted.
    let gpu = Arc::new(
        GpuEngine::new().map_err(|e| anyhow!("GPU initialization failed: {e:#}"))?
    );

    println!("CUDA initialized. GPU-only computation enabled.");

    let data_dir =
        std::env::var("DATA_DIR").unwrap_or_else(|_| "/app/data".into());

    let path = PathBuf::from(data_dir).join("model.json");

    let model = match fs::read(&path) {
        Ok(bytes) => decode_model_file(&bytes, &ModelRegistry::default())
            .map_err(|e| anyhow!("Could not parse model file {}: {e:#}", path.display()))?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Model::default(),
        Err(error) => return Err(anyhow!("Could not read model file {}: {error}", path.display())),
    };

    let state = AppState {
        model: Arc::new(RwLock::new(model)),
        gpu,
        token: std::env::var("API_TOKEN").ok(),
        path,
        registry: Arc::new(ModelRegistry::default()),
    };

    let allowed_origin = std::env::var("ALLOWED_ORIGIN")
        .map_err(|e| anyhow!("ALLOWED_ORIGIN must be configured: {e}"))?;

    let origin = HeaderValue::from_str(&allowed_origin)
        .map_err(|e| anyhow!("Invalid ALLOWED_ORIGIN: {e}"))?;

    let cors = CorsLayer::new()
        .allow_origin(origin)
        .allow_methods([
            axum::http::Method::GET,
            axum::http::Method::POST,
        ])
        .allow_headers([
            axum::http::header::CONTENT_TYPE,
            axum::http::header::AUTHORIZATION,
        ]);




    let app = Router::new()
        .route("/health", get(health))
        .route("/model-types", get(model_types))
        .route("/model", get(model_get).post(model_post))
        .route("/model/artifact", get(model_artifact_get).post(model_artifact_post))
        .route("/train", post(train))
        .route("/generate", post(generate))
        .layer(RequestBodyLimitLayer::new(512 * 1024 * 1024))
        .layer(cors)
        .with_state(state);

    let port = std::env::var("PORT")
        .unwrap_or_else(|_| "8080".into());

    let listener = tokio::net::TcpListener::bind(
        format!("0.0.0.0:{port}")
    )
    .await
    .map_err(|e| anyhow!("Could not bind HTTP listener on port {port}: {e}"))?;

    println!("CUDA-only Trip-Hop Lab backend listening on {port}");

    axum::serve(listener, app)
        .await
        .map_err(|e| anyhow!("HTTP server failed: {e}"))?;

    Ok(())
}
