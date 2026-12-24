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

mod datasets_api;
mod http;
mod models_api;
mod spectral;
mod spectral_api;
mod spectral_gpu;
mod transformer_api;

use crate::{
    http::{origin_of, require_api_token},
    model_library::ModelLibrary,
    model_registry::ModelRegistry,
    models_api::decode_model_file,
    spectral::{Model, ModelRuntimeRegistry},
    spectral_api::TrainingSession,
    spectral_gpu::GpuEngine,
};
use anyhow::{anyhow, Result};
use axum::{extract::State, http::HeaderValue, routing::get, Json, Router};
use std::{collections::HashMap, fs, path::PathBuf, sync::Arc};
use tokio::sync::RwLock;
use tower_http::{cors::CorsLayer, limit::RequestBodyLimitLayer};

#[derive(Clone)]
struct AppState {
    pub(crate) model: Arc<RwLock<Model>>,
    pub(crate) gpu: Arc<GpuEngine>,
    pub(crate) token: String,
    pub(crate) path: PathBuf,
    pub(crate) dataset_dir: PathBuf,
    pub(crate) registry: Arc<ModelRegistry>,
    pub(crate) runtimes: Arc<ModelRuntimeRegistry>,
    pub(crate) library: ModelLibrary,
    pub(crate) active_model_id: Arc<RwLock<String>>,
    pub(crate) training_sessions: Arc<RwLock<HashMap<String, TrainingSession>>>,
    /// Read-held by work that writes dataset files; write-held by deletion.
    pub(crate) dataset_lock: Arc<RwLock<()>>,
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

#[tokio::main]
async fn main() -> Result<()> {
    // A file tool: needs neither a token nor a GPU.
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments.first().is_some_and(|first| first == "add-model") {
        println!(
            "{}",
            model_publish::run(arguments.get(1..).unwrap_or_default())?
        );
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
        .merge(transformer::routes())
        .merge(gpu_check::routes())
        .merge(generation::routes())
        .merge(models_api::routes())
        .merge(spectral_api::routes())
        .merge(datasets_api::routes())
        .merge(transformer_api::routes())
        .layer(RequestBodyLimitLayer::new(http::MAX_BODY_BYTES))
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
