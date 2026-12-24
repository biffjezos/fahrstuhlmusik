mod audio_decode;
mod audio_preprocess;
mod capabilities;
mod cards;
mod codec_evaluation;
mod codec_runtime;
mod codec_training_data;
mod dataset_ingest;
mod dataset_manifest;
mod generation;
mod generator_architecture;
mod gpu_check;
mod model_publish;
mod model_store;
mod neural_artifact;
mod sequence_packing;
mod training;
mod transformer;

mod datasets_api;
mod http;
mod jobs;
mod models_api;
mod spectral;
mod spectral_api;
mod spectral_gpu;
mod transformer_api;

use crate::{
    http::{origins_of, protected, ApiToken},
    spectral_api::TrainingSession,
    spectral_gpu::GpuEngines,
};
use anyhow::{anyhow, Result};
use axum::{extract::State, routing::get, Json, Router};
use hmmly_ml_server::Authenticator;
use std::{collections::HashMap, path::PathBuf, sync::Arc};
use tokio::sync::RwLock;
use tower_http::{cors::CorsLayer, limit::RequestBodyLimitLayer};

#[derive(Clone)]
struct AppState {
    pub(crate) spectral_engines: Arc<GpuEngines>,
    pub(crate) spectral_writes: Arc<tokio::sync::Mutex<()>>,
    pub(crate) dataset_dir: PathBuf,
    pub(crate) jobs: jobs::Jobs,
    pub(crate) training_sessions: Arc<RwLock<HashMap<String, TrainingSession>>>,
    /// Read-held by work that writes dataset files; write-held by deletion.
    pub(crate) dataset_lock: Arc<RwLock<()>>,
}

async fn health(State(_s): State<AppState>) -> Json<serde_json::Value> {
    // Health describes service readiness. Model state belongs to /models.
    Json(serde_json::json!({
        "ok": true,
        "status": "ok",
        "build": std::env::var("BUILD_NUMBER").unwrap_or_else(|_| "dev".to_owned()),
        "cuda_device": "CUDA device 0",
        "cuda_required": true
    }))
}

/// Every route: the app's and the library's job routes. All but `/health` need
/// the server token. Building it panics on a path the router does not accept.
fn api(auth: Arc<dyn Authenticator>, jobs: &jobs::Jobs) -> Result<Router<AppState>> {
    let library = jobs.routes(auth.clone())?;
    let routes = Router::new()
        .merge(transformer::routes())
        .merge(gpu_check::routes())
        .merge(generation::routes())
        .merge(models_api::routes())
        .merge(spectral_api::routes())
        .merge(datasets_api::routes())
        .merge(transformer_api::routes());
    Ok(Router::new()
        .route("/health", get(health))
        .merge(protected(routes, auth))
        .merge(library.with_state(())))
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

    let token = ApiToken::new(std::env::var("API_TOKEN").ok())?;

    // The cards are detected before HTTP starts. No CPU fallback is permitted.
    let cards = cards::listed(cards::detected());
    if !cards.iter().any(|card| card.usable) {
        return Err(anyhow!("No usable NVIDIA card was found."));
    }
    for card in &cards {
        println!(
            "Card {}: {} (usable: {})",
            card.card, card.name, card.usable
        );
    }

    let data_dir = std::env::var("DATA_DIR").unwrap_or_else(|_| "/app/data".into());

    dataset_ingest::purge_unowned_data(&PathBuf::from(&data_dir).join("datasets"))
        .map_err(|e| anyhow!("Could not remove unowned dataset files: {e:#}"))?;

    let jobs = jobs::Jobs::open(&PathBuf::from(&data_dir))?;

    let state = AppState {
        jobs,
        spectral_engines: Arc::default(),
        spectral_writes: Arc::default(),
        dataset_dir: PathBuf::from(&data_dir).join("datasets"),
        training_sessions: Arc::new(RwLock::new(HashMap::new())),
        dataset_lock: Arc::new(RwLock::new(())),
    };

    let allowed_origins = std::env::var("ALLOWED_ORIGINS")
        .map_err(|e| anyhow!("ALLOWED_ORIGINS must be configured: {e}"))?;

    let cors = CorsLayer::new()
        .allow_origin(origins_of(&allowed_origins)?)
        .allow_methods([
            axum::http::Method::GET,
            axum::http::Method::POST,
            axum::http::Method::PUT,
            axum::http::Method::DELETE,
        ])
        .allow_headers([
            axum::http::header::CONTENT_TYPE,
            axum::http::header::AUTHORIZATION,
            axum::http::HeaderName::from_static("upload-offset"),
        ]);

    let app = api(Arc::new(token), &state.jobs)?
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

#[cfg(test)]
mod tests {
    #[test]
    fn every_route_path_is_accepted() {
        let auth = super::ApiToken::new(Some("x".repeat(32))).unwrap();
        let directory = std::env::temp_dir().join(format!("routes-{}", std::process::id()));
        let jobs = crate::jobs::test_jobs(&directory);
        assert!(super::api(std::sync::Arc::new(auth), &jobs).is_ok());
        let _ = std::fs::remove_dir_all(directory);
    }
}
