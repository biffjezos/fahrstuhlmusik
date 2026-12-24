//! The server's model library routes.
use crate::{
    http::{api_error, require_token, MAX_BODY_BYTES},
    model_registry::{
        self, ModelArtifact, ModelRegistry, ModelType, TrainingMetadata, CURRENT_FORMAT_VERSION,
    },
    neural_artifact,
    spectral::{valid_spectral_model, Model},
    transformer_api::download_transformer_model,
    AppState,
};
use anyhow::{anyhow, Result};
use axum::{
    body::{to_bytes, Body},
    extract::{rejection::JsonRejection, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use std::fs;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/model-types", get(model_types))
        .route("/model/artifact", get(model_artifact_get))
        .route("/models", get(models_list).post(models_import))
        .route("/models/snapshot", post(models_snapshot))
        .route("/models/:id", get(models_get).delete(models_delete))
        .route("/models/:id/activate", post(models_activate))
        .route("/models/:id/download", get(download_transformer_model))
}

#[derive(Deserialize)]
pub(crate) struct CreateModelRequest {
    model_id: String,
    name: String,
}

async fn model_types() -> Json<Vec<model_registry::ModelTypeInfo>> {
    Json(ModelRegistry::default().list())
}

pub(crate) fn model_artifact(model: &Model, model_id: &str) -> Result<ModelArtifact> {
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

pub(crate) fn decode_model_file(bytes: &[u8], registry: &ModelRegistry) -> Result<Model> {
    let artifact: ModelArtifact = serde_json::from_slice(bytes)?;
    registry
        .validate_artifact(&artifact)
        .map_err(|e| anyhow!(e))?;
    if artifact.model_type != ModelType::Spectral {
        return Err(anyhow!(
            "This backend cannot load model type '{}'.",
            artifact.model_type.as_str()
        ));
    }
    Model::from_weights(artifact.weights)
}

async fn model_artifact_get(State(s): State<AppState>, headers: HeaderMap) -> Response {
    require_token!(s, headers);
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

pub(crate) async fn persist_model(state: &AppState, model: &Model) -> Result<()> {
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

async fn models_snapshot(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<CreateModelRequest>, JsonRejection>,
) -> Response {
    require_token!(s, headers);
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
    require_token!(s, headers);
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
pub(crate) fn spectral_entries(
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

async fn models_import(State(s): State<AppState>, headers: HeaderMap, body: Body) -> Response {
    require_token!(s, headers);
    // Read after the token check: model files are far over axum's JSON limit.
    let parsed = match to_bytes(body, MAX_BODY_BYTES).await {
        Ok(bytes) => serde_json::from_slice::<ModelArtifact>(&bytes).map_err(|e| e.to_string()),
        Err(e) => Err(e.to_string()),
    };
    let artifact = match parsed {
        Ok(value) => value,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", e),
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
    require_token!(s, headers);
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
    require_token!(s, headers);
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
    require_token!(s, headers);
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
