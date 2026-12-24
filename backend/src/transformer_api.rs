//! Transformer model file routes.
use crate::{
    generator_architecture,
    http::{api_error, require_token},
    neural_artifact, AppState,
};
use axum::{
    body::Body,
    extract::{Path, State},
    http::{HeaderMap, HeaderValue, StatusCode},
    response::Response,
    routing::get,
    Json, Router,
};

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route(
            "/models/transformer/architecture",
            get(transformer_architecture),
        )
        .route(
            "/models/transformer/{model_id}/revisions/{job_id}/artifact",
            get(download_transformer_revision),
        )
}

/// The download header for a file name made of checked IDs.
fn attachment(name: &str) -> HeaderValue {
    HeaderValue::from_str(&format!("attachment; filename={name}"))
        .unwrap_or_else(|_| HeaderValue::from_static("attachment"))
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
        .join(&model_id)
        .join("revisions")
        .join(&job_id)
        .join("model.safetensors");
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
