//! Dataset routes.
use crate::{
    claims,
    dataset_ingest::{self, UploadRefused},
    http::{api_error, ApiJson},
    AppState,
};
use axum::{
    body::{to_bytes, Body},
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post, put},
    Json, Router,
};
use hmmly_dataset::DatasetManifest;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/datasets/validate", post(validate_dataset_manifest))
        .route("/datasets/{dataset_id}", delete(delete_dataset))
        .route("/datasets/{dataset_id}/status", get(dataset_status))
        .route(
            "/datasets/{dataset_id}/items/{item_id}/availability",
            get(dataset_item_availability),
        )
        .route(
            "/datasets/{dataset_id}/items/{item_id}/uploads",
            post(create_dataset_upload),
        )
        .route(
            "/datasets/{dataset_id}/items/{item_id}/uploads/{upload_id}",
            get(dataset_upload_progress),
        )
        .route(
            "/datasets/{dataset_id}/items/{item_id}/uploads/{upload_id}/chunks",
            put(append_dataset_upload_chunk),
        )
        .route(
            "/datasets/{dataset_id}/items/{item_id}/uploads/{upload_id}/complete",
            post(finalize_dataset_upload),
        )
}

async fn validate_dataset_manifest(
    State(s): State<AppState>,
    ApiJson(mut manifest): ApiJson<DatasetManifest>,
) -> Response {
    let _guard = s.dataset_lock.clone().read_owned().await;
    // Submitting more tracks for an existing dataset adds them to it.
    if let Ok(stored) = dataset_ingest::load_manifest(&s.dataset_dir, &manifest.dataset_id).await {
        if let Err(error) = manifest.add_stored_items(stored) {
            return api_error(
                StatusCode::CONFLICT,
                "DATASET_ITEM_CONFLICT",
                error.to_string(),
            );
        }
    }
    if let Err(error) = manifest.validate() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_DATASET_MANIFEST",
            error.to_string(),
        );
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
            hmmly_dataset::DatasetSplit::Train => train_items += 1,
            hmmly_dataset::DatasetSplit::Validation => validation_items += 1,
            hmmly_dataset::DatasetSplit::Test => test_items += 1,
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

async fn dataset_status(State(s): State<AppState>, Path(dataset_id): Path<String>) -> Response {
    match dataset_ingest::dataset_status(&s.dataset_dir, &dataset_id).await {
        Ok(status) => Json(status).into_response(),
        Err(error) => api_error(
            StatusCode::NOT_FOUND,
            "DATASET_STATUS_UNAVAILABLE",
            format!("{error:#}"),
        ),
    }
}

async fn delete_dataset(State(s): State<AppState>, Path(dataset_id): Path<String>) -> Response {
    let Ok(guard) = s.dataset_lock.clone().try_write_owned() else {
        return api_error(
            StatusCode::CONFLICT,
            "DATASET_BUSY",
            "Dataset work is in progress. Try again when it has finished.",
        );
    };
    if claims::any_card_in_use() {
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
    Path((dataset_id, item_id)): Path<(String, String)>,
) -> Response {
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
    Path((dataset_id, item_id)): Path<(String, String)>,
) -> Response {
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
    Path((dataset_id, item_id, upload_id)): Path<(String, String, String)>,
) -> Response {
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
    // Only now: a lock held while the client sends would stall every writer,
    // and all that queue behind one.
    let _guard = s.dataset_lock.clone().read_owned().await;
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
            let status = match error.downcast_ref::<UploadRefused>() {
                Some(UploadRefused::Offset { .. } | UploadRefused::Busy) => StatusCode::CONFLICT,
                Some(UploadRefused::TooLarge) => StatusCode::PAYLOAD_TOO_LARGE,
                None => StatusCode::BAD_REQUEST,
            };
            api_error(status, "UPLOAD_CHUNK_FAILED", format!("{error:#}"))
        }
    }
}

async fn finalize_dataset_upload(
    State(s): State<AppState>,
    Path((dataset_id, item_id, upload_id)): Path<(String, String, String)>,
) -> Response {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::Arc, time::Duration};

    #[tokio::test]
    async fn a_stalled_chunk_upload_holds_no_dataset_lock() {
        let root = std::env::temp_dir().join(format!("stalled-chunk-{}", std::process::id()));
        let state = AppState {
            jobs: crate::jobs::test_jobs(&root),
            spectral_engines: Arc::default(),
            dataset_dir: root.clone(),
            training_sessions: Arc::default(),
            dataset_lock: Arc::default(),
        };
        // A client that announces a chunk and never sends it.
        let body = Body::from_stream(futures_util::stream::pending::<Result<Vec<u8>, String>>());
        let mut headers = HeaderMap::new();
        headers.insert("upload-offset", 0.into());
        let path = Path(("d".to_owned(), "i".to_owned(), "u".to_owned()));
        let upload = tokio::spawn(append_dataset_upload_chunk(
            State(state.clone()),
            headers,
            path,
            body,
        ));
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!upload.is_finished());

        // Cleanup gets the lock, and the next request after it.
        let limit = Duration::from_secs(1);
        drop(
            tokio::time::timeout(limit, state.dataset_lock.write())
                .await
                .expect("cleanup waited for the upload"),
        );
        drop(
            tokio::time::timeout(limit, state.dataset_lock.read())
                .await
                .expect("a dataset request waited for the upload"),
        );
        upload.abort();
        let _ = std::fs::remove_dir_all(root);
    }
}
