//! Dataset routes.
use crate::{
    claims, codec_evaluation, dataset_ingest,
    dataset_manifest::{self, DatasetManifest},
    http::api_error,
    AppState,
};
use axum::{
    body::{to_bytes, Body},
    extract::{rejection::JsonRejection, Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post, put},
    Json, Router,
};
use serde::Deserialize;
use std::sync::Arc;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/datasets/validate", post(validate_dataset_manifest))
        .route("/datasets/{dataset_id}", delete(delete_dataset))
        .route("/datasets/{dataset_id}/status", get(dataset_status))
        .route(
            "/datasets/{dataset_id}/splits/assign",
            post(assign_dataset_splits),
        )
        .route(
            "/datasets/{dataset_id}/metadata/parse-filenames",
            post(parse_dataset_filenames),
        )
        .route(
            "/datasets/{dataset_id}/codec-evaluation/run",
            post(evaluate_dataset_codecs),
        )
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

#[derive(Deserialize)]
pub(crate) struct ParseFilenameMetadataRequest {
    items: Vec<ParseFilenameMetadataItem>,
}
#[derive(Deserialize)]
pub(crate) struct ParseFilenameMetadataItem {
    item_id: String,
    filename: String,
    kind: dataset_manifest::FilenameKind,
}
#[derive(Deserialize)]
pub(crate) struct AssignDatasetSplitsRequest {
    seed: String,
    train_ratio: f64,
    validation_ratio: f64,
    test_ratio: f64,
}

async fn validate_dataset_manifest(
    State(s): State<AppState>,
    payload: std::result::Result<Json<DatasetManifest>, JsonRejection>,
) -> Response {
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
    Path(dataset_id): Path<String>,
    payload: std::result::Result<Json<ParseFilenameMetadataRequest>, JsonRejection>,
) -> Response {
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
    Path(dataset_id): Path<String>,
    payload: std::result::Result<Json<AssignDatasetSplitsRequest>, JsonRejection>,
) -> Response {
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

async fn evaluate_dataset_codecs(
    State(s): State<AppState>,
    Path(dataset_id): Path<String>,
) -> Response {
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
    use std::time::Duration;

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
