//! The server's model routes. None of them knows a model type.
use crate::{
    cards::{self, Claim, Lease},
    http::{api_error, MAX_BODY_BYTES},
    model_store::{self, Added},
    AppState,
};
use anyhow::Result;
use axum::{
    body::{to_bytes, Body},
    extract::{rejection::JsonRejection, Path, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::json;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/models", get(list).post(import))
        .route("/models/{id}", delete(remove))
        .route("/models/{id}/file", get(export))
        .route("/models/{id}/copy", post(copy))
}

/// Run file work off the request threads; its failure answers `code`.
async fn blocking<T: Send + 'static>(
    code: &'static str,
    status: StatusCode,
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> std::result::Result<T, Response> {
    match tokio::task::spawn_blocking(work).await {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => Err(api_error(status, code, format!("{error:#}"))),
        Err(error) => Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            code,
            format!("{error:#}"),
        )),
    }
}

fn taken() -> Response {
    api_error(
        StatusCode::CONFLICT,
        "MODEL_EXISTS",
        "A model with this name already exists. Delete it first or choose another name.",
    )
}

async fn list(State(s): State<AppState>) -> Response {
    let root = s.dataset_dir.clone();
    let listed = blocking(
        "MODEL_LIST_FAILED",
        StatusCode::INTERNAL_SERVER_ERROR,
        move || model_store::list(&root),
    );
    match listed.await {
        Ok(models) => Json(models).into_response(),
        Err(response) => response,
    }
}

async fn import(State(s): State<AppState>, body: Body) -> Response {
    // Read after the token check: model files are far over axum's JSON limit.
    let bytes = match to_bytes(body, MAX_BODY_BYTES).await {
        Ok(bytes) => bytes,
        Err(error) => {
            return api_error(StatusCode::BAD_REQUEST, "UPLOAD_FAILED", format!("{error}"))
        }
    };
    let root = s.dataset_dir.clone();
    let added = blocking(
        "INVALID_MODEL",
        StatusCode::UNPROCESSABLE_ENTITY,
        move || {
            let added = model_store::add(&root, &bytes)?;
            // A file brought in from outside is taken to be a trained model.
            if let Added::Stored(id) = &added {
                model_store::mark_trained(&root, id)?;
            }
            Ok(added)
        },
    );
    match added.await {
        Ok(Added::Stored(id)) => {
            (StatusCode::CREATED, Json(json!({"model_id": id}))).into_response()
        }
        Ok(Added::Taken) => taken(),
        Ok(Added::Busy(claim)) => cards::busy_response(claim),
        Err(response) => response,
    }
}

async fn export(State(s): State<AppState>, Path(id): Path<String>) -> Response {
    let root = s.dataset_dir.clone();
    let name = id.clone();
    let read = blocking("MODEL_NOT_FOUND", StatusCode::NOT_FOUND, move || {
        let path = model_store::file(&root, &name)?;
        // Only a model is handed out.
        model_store::inspect(&path)?;
        Ok(std::fs::read(path)?)
    });
    match read.await {
        Ok(bytes) => (
            [
                (header::CONTENT_TYPE, "application/octet-stream"),
                (header::CACHE_CONTROL, "no-store"),
            ],
            bytes,
        )
            .into_response(),
        Err(response) => response,
    }
}

#[derive(Deserialize)]
struct CopyRequest {
    model_id: String,
}

async fn copy(
    State(s): State<AppState>,
    Path(id): Path<String>,
    payload: std::result::Result<Json<CopyRequest>, JsonRejection>,
) -> Response {
    let Json(request) = match payload {
        Ok(value) => value,
        Err(error) => {
            return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", format!("{error}"))
        }
    };
    let root = s.dataset_dir.clone();
    let to = request.model_id.clone();
    let copied = blocking("MODEL_COPY_FAILED", StatusCode::BAD_REQUEST, move || {
        model_store::copy(&root, &id, &to)
    });
    match copied.await {
        Ok(Added::Stored(_)) => (
            StatusCode::CREATED,
            Json(json!({"model_id": request.model_id})),
        )
            .into_response(),
        Ok(Added::Taken) => taken(),
        Ok(Added::Busy(claim)) => cards::busy_response(claim),
        Err(response) => response,
    }
}

async fn remove(State(s): State<AppState>, Path(id): Path<String>) -> Response {
    // A running job writes into its model's folder.
    let root = s.dataset_dir.clone();
    let mut claims = vec![Claim::EveryCard];
    // A name that is not allowed has no folder; deleting it fails below.
    claims.extend(model_store::folder(&root, &id).ok().map(Claim::Model));
    let _lease = match Lease::acquire(claims) {
        Ok(lease) => lease,
        Err(taken) => return cards::busy_response(taken),
    };
    let deleted = blocking("MODEL_NOT_FOUND", StatusCode::NOT_FOUND, move || {
        model_store::delete(&root, &id)
    });
    match deleted.await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(response) => response,
    }
}
