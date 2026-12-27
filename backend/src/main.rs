mod audio_decode;
mod auth;
mod capabilities;
mod claims;
mod codec_runtime;
mod codec_training_data;
mod compute;
mod dataset_ingest;
mod digest;
mod files;
mod frames;
mod generation;
mod gpu_check;
mod model_publish;
mod model_store;
mod tokenization;
mod train_job;
mod training;
mod transformer;

mod datasets_api;
mod http;
mod jobs;
mod models_api;
mod songs;
mod spectral_api;

use crate::http::{origins_of, protected};
use anyhow::{anyhow, Result};
use auth::ServerToken;
use axum::{extract::State, routing::get, Json, Router};
use hmmly_auth_core::TrustedProxies;
use hmmly_ml_server::Authenticator;
use std::{
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::PathBuf,
    sync::Arc,
};
use tokio::sync::RwLock;
use tower_http::{cors::CorsLayer, limit::RequestBodyLimitLayer};

#[derive(Clone)]
struct AppState {
    pub(crate) spectral_engines: Arc<compute::SpectralEngines>,
    pub(crate) dataset_dir: PathBuf,
    pub(crate) jobs: jobs::Jobs,
    /// Read-held by work that writes dataset files; write-held by deletion.
    pub(crate) dataset_lock: Arc<RwLock<()>>,
    pub(crate) tokenizing: Arc<tokenization::Queue>,
    pub(crate) seen: auth::Seen,
}

/// The state of a server that keeps everything under `root`.
#[cfg(test)]
pub(crate) fn test_state(root: &std::path::Path) -> AppState {
    AppState {
        jobs: jobs::test_jobs(root),
        spectral_engines: Arc::default(),
        dataset_dir: root.to_path_buf(),
        dataset_lock: Arc::default(),
        tokenizing: tokenization::Queue::new(root.to_path_buf(), Arc::default()),
        seen: auth::Seen::default(),
    }
}

async fn health(State(_s): State<AppState>) -> Json<serde_json::Value> {
    // Health describes service readiness. Model state belongs to /models.
    Json(serde_json::json!({
        "ok": true,
        "status": "ok",
        "build": std::env::var("BUILD_NUMBER").unwrap_or_else(|_| "dev".to_owned())
    }))
}

/// Every route: the app's and the library's job routes. All but `/health` need
/// the server token. Building it panics on a path the router does not accept.
fn api(
    auth: Arc<dyn Authenticator>,
    jobs: &jobs::Jobs,
    proxies: TrustedProxies,
) -> Result<Router<AppState>> {
    let library = jobs.routes(auth.clone())?;
    let artifacts = models_api::claimed(jobs.artifact_routes(auth.clone())?);
    let routes = Router::new()
        .merge(transformer::routes())
        .merge(train_job::routes())
        .merge(gpu_check::routes())
        .merge(generation::routes())
        .merge(models_api::routes())
        .merge(spectral_api::routes())
        .merge(datasets_api::routes())
        .merge(songs::routes());
    let guarded = Router::new()
        .merge(protected(routes, auth.clone()))
        .merge(protected(artifacts, auth).with_state(()))
        .merge(library.with_state(()));
    Ok(auth::throttled(guarded, proxies).route("/health", get(health)))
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

    let token = ServerToken::new(std::env::var("API_TOKEN").ok())?;
    let proxies = auth::proxies(std::env::var("TRUSTED_PROXY_HOPS").ok().as_deref())?;

    // Detected before HTTP starts.
    let offers = compute::offers();
    for offer in offers {
        match &offer.reason {
            Some(reason) => println!("{}: not available ({reason})", offer.name),
            None => {
                for card in &offer.cards {
                    println!(
                        "{} card {}: {} (usable: {})",
                        offer.name, card.card, card.name, card.usable
                    );
                }
            }
        }
    }
    if !offers
        .iter()
        .flat_map(|offer| &offer.cards)
        .any(|c| c.usable)
    {
        return Err(anyhow!(
            "Nothing to compute on: no usable CUDA or Vulkan card, and the CPU is not switched on (ENABLE_CPU=1)."
        ));
    }

    let data_dir = std::env::var("DATA_DIR").unwrap_or_else(|_| "/app/data".into());

    dataset_ingest::purge_unowned_data(&PathBuf::from(&data_dir).join("datasets"))
        .map_err(|e| anyhow!("Could not remove unowned dataset files: {e:#}"))?;

    let jobs = jobs::Jobs::open(&PathBuf::from(&data_dir))?;

    let dataset_dir = PathBuf::from(&data_dir).join("datasets");
    let dataset_lock = Arc::new(RwLock::new(()));
    let state = AppState {
        jobs,
        spectral_engines: Arc::default(),
        tokenizing: tokenization::Queue::new(dataset_dir.clone(), dataset_lock.clone()),
        dataset_dir,
        dataset_lock,
        seen: token.seen(),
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
            axum::http::HeaderName::from_static("source-sha256"),
            axum::http::HeaderName::from_static("input-version"),
        ]);

    let app = api(Arc::new(token), &state.jobs, proxies)?
        .layer(RequestBodyLimitLayer::new(http::MAX_BODY_BYTES))
        .layer(axum::middleware::from_fn(http::resume))
        .layer(cors)
        .with_state(state);

    let port = std::env::var("PORT").unwrap_or_else(|_| "8080".into());

    let address = bind_address(std::env::var("BIND_ADDRESS").ok().as_deref())?;

    let listener = tokio::net::TcpListener::bind(SocketAddr::new(
        address,
        port.parse()
            .map_err(|_| anyhow!("PORT must be a number from 1 to 65535."))?,
    ))
    .await
    .map_err(|e| anyhow!("Could not bind HTTP listener on port {port}: {e}"))?;

    println!("Fahrstuhlmusik backend listening on {address} port {port}");

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await
    .map_err(|e| anyhow!("HTTP server failed: {e}"))?;

    Ok(())
}

/// Where to listen: this machine only, unless `BIND_ADDRESS` says otherwise.
/// The server speaks plain HTTP, so anything public has to sit behind
/// something that terminates TLS.
fn bind_address(value: Option<&str>) -> Result<IpAddr> {
    match value.map(str::trim).filter(|value| !value.is_empty()) {
        None => Ok(IpAddr::V4(Ipv4Addr::LOCALHOST)),
        Some(value) => value
            .parse()
            .map_err(|_| anyhow!("BIND_ADDRESS must be an IP address, not '{value}'.")),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn listens_on_this_machine_only_unless_told() {
        let local = "127.0.0.1".parse::<std::net::IpAddr>().unwrap();
        for unset in [None, Some(""), Some("  ")] {
            assert_eq!(super::bind_address(unset).unwrap(), local);
        }
        assert_eq!(
            super::bind_address(Some("0.0.0.0")).unwrap(),
            "0.0.0.0".parse::<std::net::IpAddr>().unwrap()
        );
        assert!(super::bind_address(Some("localhost:80")).is_err());
    }

    #[test]
    fn every_route_path_is_accepted() {
        let auth = super::ServerToken::new(Some("x".repeat(32))).unwrap();
        let directory = std::env::temp_dir().join(format!("routes-{}", std::process::id()));
        let jobs = crate::jobs::test_jobs(&directory);
        assert!(super::api(std::sync::Arc::new(auth), &jobs, Default::default()).is_ok());
        let _ = std::fs::remove_dir_all(directory);
    }
}
