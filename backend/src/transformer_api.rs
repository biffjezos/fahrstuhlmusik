//! Transformer model file routes.
use crate::{
    generator_architecture,
    http::{api_error, require_token, MAX_BODY_BYTES},
    neural_artifact, AppState,
};
use anyhow::Result;
use axum::{
    body::{to_bytes, Body},
    extract::{Path, State},
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use std::fs;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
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
}

async fn import_transformer_artifact(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(model_id): Path<String>,
    body: Body,
) -> Response {
    require_token!(s, headers);
    if !neural_artifact::safe_id(&model_id) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_MODEL_ID",
            "Model ID contains unsupported characters.",
        );
    }
    let bytes = match to_bytes(body, MAX_BODY_BYTES).await {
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

/// The download header for a file name made of checked IDs.
fn attachment(name: &str) -> HeaderValue {
    HeaderValue::from_str(&format!("attachment; filename={name}"))
        .unwrap_or_else(|_| HeaderValue::from_static("attachment"))
}

pub(crate) async fn download_transformer_model(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(model_id): Path<String>,
) -> Response {
    require_token!(s, headers);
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
                attachment(&format!("{model_id}.safetensors")),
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
    require_token!(s, headers);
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
    require_token!(s, headers);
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
                attachment(&format!("{model_id}-{job_id}.safetensors")),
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
