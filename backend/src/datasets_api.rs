//! Dataset routes.
use crate::{
    claims::{self, Claim, Lease},
    codec_runtime,
    compute::{self, Backend},
    dataset_ingest::{self, UploadRefused},
    frames,
    http::{api_error, ApiJson},
    tokenization::{Product, State as Processing},
    AppState,
};
use axum::{
    body::{to_bytes, Body},
    extract::{Path, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post, put},
    Json, Router,
};
use hmmly_dataset::{DatasetItem, DatasetManifest};
use hmmly_ml_audio::codec::INPUT_VERSION;
use serde::Deserialize;
use tokio::io::AsyncReadExt;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/datasets/validate", post(validate_dataset_manifest))
        .route("/datasets", get(list_datasets))
        .route(
            "/datasets/{dataset_id}",
            get(dataset_manifest).delete(delete_dataset),
        )
        .route("/datasets/{dataset_id}/status", get(dataset_status))
        .route(
            "/datasets/{dataset_id}/items/{item_id}/availability",
            get(dataset_item_availability),
        )
        .route(
            "/datasets/{dataset_id}/items/{item_id}/tokens",
            put(put_dataset_tokens),
        )
        .route("/audio/{sha256}", delete(delete_audio))
        .route("/recordings", get(list_recordings))
        .route("/recordings/{sha256}", delete(delete_recording))
        .route(
            "/audio/{sha256}/tokens",
            get(audio_tokens)
                .post(tokenize_audio)
                .delete(stop_audio_tokens),
        )
        .route(
            "/audio/{sha256}/tokens/{input_version}",
            get(audio_token_file),
        )
        .route(
            "/audio/{sha256}/frames/{fft_size}/data",
            get(audio_frame_file),
        )
        .route(
            "/audio/{sha256}/frames/{fft_size}",
            get(audio_frames)
                .post(make_audio_frames)
                .delete(stop_audio_frames),
        )
        .route(
            "/datasets/{dataset_id}/items/{item_id}/frames/{fft_size}",
            get(dataset_item_frames).put(put_dataset_frames),
        )
        .route("/audio/{sha256}/uploads", post(create_audio_upload))
        .route(
            "/audio/{sha256}/uploads/{upload_id}",
            get(audio_upload_progress),
        )
        .route(
            "/audio/{sha256}/uploads/{upload_id}/chunks",
            put(append_audio_upload_chunk),
        )
        .route(
            "/audio/{sha256}/uploads/{upload_id}/complete",
            post(finalize_audio_upload),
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

/// The training manifests the server holds, each in short.
async fn list_datasets(State(s): State<AppState>) -> Response {
    let guard = s.dataset_lock.clone().read_owned().await;
    let root = s.dataset_dir.clone();
    let listed = tokio::task::spawn_blocking(move || {
        let _guard = guard;
        dataset_ingest::manifests(&root)
    })
    .await;
    match listed {
        Ok(Ok(manifests)) => Json(
            manifests
                .iter()
                .map(|manifest| {
                    serde_json::json!({
                        "dataset_id": manifest.dataset_id,
                        "description": manifest.description,
                        "item_count": manifest.items.len(),
                        "duration_ms": manifest.items.iter().map(|item| item.duration_ms).sum::<u64>(),
                    })
                })
                .collect::<Vec<_>>(),
        )
        .into_response(),
        Ok(Err(error)) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "DATASET_LIST_FAILED",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "DATASET_LIST_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

async fn dataset_manifest(State(s): State<AppState>, Path(dataset_id): Path<String>) -> Response {
    let _guard = s.dataset_lock.clone().read_owned().await;
    match dataset_ingest::load_manifest(&s.dataset_dir, &dataset_id).await {
        Ok(manifest) => Json(manifest).into_response(),
        Err(error) => api_error(
            StatusCode::NOT_FOUND,
            "DATASET_MANIFEST_NOT_FOUND",
            format!("{error:#}"),
        ),
    }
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
    // Available is what training can use: the item's tokens. The audio is read
    // only where there are none yet: checking and decoding it takes long.
    let adopt = || {
        let (root, dataset_id, item) = (s.dataset_dir.clone(), dataset_id.clone(), item.clone());
        tokio::task::spawn_blocking(move || codec_runtime::adopt_tokens(&root, &dataset_id, &item))
    };
    let found = async {
        if adopt().await?? {
            return anyhow::Ok(true);
        }
        dataset_ingest::reuse_existing_object(&s.dataset_dir, &dataset_id, &item).await?;
        adopt().await?
    };
    match found.await {
        Ok(available) => Json(serde_json::json!({ "available": available })).into_response(),
        Err(error) => api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "EXISTING_AUDIO_OBJECT_INVALID",
            format!("{error:#}"),
        ),
    }
}

/// A token file made in the browser, for one manifest item. The request names
/// the source it was made from and how the audio reached the encoder, so that
/// tokens of other audio or another version are not taken.
async fn put_dataset_tokens(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path((dataset_id, item_id)): Path<(String, String)>,
    body: Body,
) -> Response {
    let header = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
    let (Some(source), Some(version)) = (header("source-sha256"), header("input-version")) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_TOKEN_UPLOAD",
            "Provide the Source-Sha256 and Input-Version headers.",
        );
    };
    if version != INPUT_VERSION {
        return api_error(
            StatusCode::CONFLICT,
            "TOKEN_VERSION_MISMATCH",
            format!("The server takes tokens of version {INPUT_VERSION}. Reload the page."),
        );
    }
    let source = source.to_owned();
    // Not held while the client sends: see the chunks of an upload.
    let item = {
        let _guard = s.dataset_lock.clone().read_owned().await;
        match token_item(&s.dataset_dir, &dataset_id, &item_id, &source).await {
            Ok(item) => item,
            Err(refused) => return refused,
        }
    };
    let bytes = match to_bytes(body, codec_runtime::token_file_bound(item.duration_ms)).await {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "TOKEN_FILE_TOO_LARGE",
                format!("{error}"),
            )
        }
    };
    store_token_file(&s, dataset_id, &item_id, &source, bytes.to_vec()).await
}

/// The item tokens of `source` are for, as the dataset declares it now.
async fn token_item(
    root: &std::path::Path,
    dataset_id: &str,
    item_id: &str,
    source: &str,
) -> Result<DatasetItem, Response> {
    let item = dataset_ingest::load_manifest_item(root, dataset_id, item_id)
        .await
        .map_err(|error| {
            api_error(
                StatusCode::NOT_FOUND,
                "DATASET_ITEM_NOT_REGISTERED",
                format!("{error:#}"),
            )
        })?;
    if !item.audio_sha256.eq_ignore_ascii_case(source) {
        return Err(api_error(
            StatusCode::CONFLICT,
            "TOKEN_SOURCE_MISMATCH",
            "These tokens were made from other audio than the manifest declares.",
        ));
    }
    Ok(item)
}

/// Keep a received token file. The item is looked up again: the dataset may
/// have changed while the file arrived.
async fn store_token_file(
    s: &AppState,
    dataset_id: String,
    item_id: &str,
    source: &str,
    bytes: Vec<u8>,
) -> Response {
    let guard = s.dataset_lock.clone().read_owned().await;
    let item = match token_item(&s.dataset_dir, &dataset_id, item_id, source).await {
        Ok(item) => item,
        Err(refused) => return refused,
    };
    let root = s.dataset_dir.clone();
    let stored = tokio::task::spawn_blocking(move || {
        let _guard = guard;
        codec_runtime::store_tokens(&root, &dataset_id, &item, &bytes)
    })
    .await;
    match stored {
        Ok(Ok(receipt)) => (StatusCode::CREATED, Json(receipt)).into_response(),
        Ok(Err(error)) => api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "INVALID_TOKEN_FILE",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "TOKEN_UPLOAD_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizeRequest {
    backend: Backend,
    card: u32,
}

fn invalid_digest() -> Response {
    api_error(
        StatusCode::BAD_REQUEST,
        "INVALID_AUDIO_DIGEST",
        "Name the audio by its SHA-256.",
    )
}

/// Tokenize a recording the server holds, as part of processing it.
async fn tokenize_audio(
    State(s): State<AppState>,
    Path(sha256): Path<String>,
    ApiJson(request): ApiJson<TokenizeRequest>,
) -> Response {
    let Ok(digest) = dataset_ingest::digest_key(&sha256) else {
        return invalid_digest();
    };
    if let Err(message) = compute::chosen(compute::offers(), request.backend, &[request.card]) {
        return compute::invalid(message);
    }
    if !codec_runtime::has_audio_tokens(&s.dataset_dir, &digest)
        && dataset_ingest::audio_path(&s.dataset_dir, &digest).is_err()
    {
        return api_error(
            StatusCode::NOT_FOUND,
            "AUDIO_NOT_ON_SERVER",
            "The server does not hold this recording. Process it again.",
        );
    }
    let product = Product::Tokens {
        backend: request.backend,
        card: request.card,
    };
    Json(queued(&s, &digest, product).await).into_response()
}

/// Queue a recording. Where its result exists already, audio sent for it is
/// not kept.
async fn queued(s: &AppState, digest: &str, product: Product) -> Processing {
    let state = s.tokenizing.add(digest, product);
    if state == Processing::Done {
        let _guard = s.dataset_lock.clone().write_owned().await;
        s.tokenizing.release(digest);
    }
    state
}

/// Tokens are the same on every device, so asking about them names none.
const TOKENS: Product = Product::Tokens {
    backend: Backend::Cpu,
    card: 0,
};

async fn audio_tokens(State(s): State<AppState>, Path(sha256): Path<String>) -> Response {
    let Ok(digest) = dataset_ingest::digest_key(&sha256) else {
        return invalid_digest();
    };
    Json(s.tokenizing.state(&digest, TOKENS)).into_response()
}

async fn stop_audio_tokens(State(s): State<AppState>, Path(sha256): Path<String>) -> Response {
    let Ok(digest) = dataset_ingest::digest_key(&sha256) else {
        return invalid_digest();
    };
    s.tokenizing.cancel(&digest, Some(TOKENS));
    StatusCode::NO_CONTENT.into_response()
}

fn frames_of(sha256: &str, fft_size: u32) -> Result<(String, Product), Response> {
    let digest = dataset_ingest::digest_key(sha256).map_err(|_| invalid_digest())?;
    fahrstuhlmusik_song::spectral::preprocessing(fft_size).map_err(invalid_window)?;
    Ok((digest, Product::Frames { fft_size }))
}

fn invalid_window(error: anyhow::Error) -> Response {
    api_error(
        StatusCode::BAD_REQUEST,
        "INVALID_PREPROCESSING",
        format!("{error:#}"),
    )
}

/// Make the frames of a recording the server holds, as part of processing it.
async fn make_audio_frames(
    State(s): State<AppState>,
    Path((sha256, fft_size)): Path<(String, u32)>,
) -> Response {
    let (digest, product) = match frames_of(&sha256, fft_size) {
        Ok(found) => found,
        Err(refused) => return refused,
    };
    if !frames::audio_path(&s.dataset_dir, fft_size, &digest).is_file()
        && dataset_ingest::audio_path(&s.dataset_dir, &digest).is_err()
    {
        return api_error(
            StatusCode::NOT_FOUND,
            "AUDIO_NOT_ON_SERVER",
            "The server does not hold this recording. Process it again.",
        );
    }
    Json(queued(&s, &digest, product).await).into_response()
}

async fn audio_frames(
    State(s): State<AppState>,
    Path((sha256, fft_size)): Path<(String, u32)>,
) -> Response {
    match frames_of(&sha256, fft_size) {
        Ok((digest, product)) => Json(s.tokenizing.state(&digest, product)).into_response(),
        Err(refused) => refused,
    }
}

async fn stop_audio_frames(
    State(s): State<AppState>,
    Path((sha256, fft_size)): Path<(String, u32)>,
) -> Response {
    match frames_of(&sha256, fft_size) {
        Ok((digest, product)) => {
            s.tokenizing.cancel(&digest, Some(product));
            StatusCode::NO_CONTENT.into_response()
        }
        Err(refused) => refused,
    }
}

/// The processed form of a recording, for the page to hand to the server that
/// trains on it. Only tokens and frames are served, never audio.
async fn processed_file(path: std::path::PathBuf) -> Response {
    let file = match tokio::fs::File::open(path).await {
        Ok(file) => file,
        Err(_) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "NOT_PROCESSED",
                "The server does not hold this recording processed that way. Process it again.",
            )
        }
    };
    let pieces = futures_util::stream::try_unfold(file, |mut file| async move {
        let mut piece = vec![0; 1 << 20];
        let read = file.read(&mut piece).await?;
        piece.truncate(read);
        Ok::<_, std::io::Error>((read > 0).then_some((piece, file)))
    });
    (
        [(header::CONTENT_TYPE, "application/octet-stream")],
        Body::from_stream(pieces),
    )
        .into_response()
}

async fn audio_token_file(
    State(s): State<AppState>,
    Path((sha256, input_version)): Path<(String, String)>,
) -> Response {
    let Ok(digest) = dataset_ingest::digest_key(&sha256) else {
        return invalid_digest();
    };
    if input_version != INPUT_VERSION {
        return api_error(
            StatusCode::CONFLICT,
            "TOKEN_VERSION_MISMATCH",
            format!("The server makes tokens of version {INPUT_VERSION}. Reload the page."),
        );
    }
    processed_file(codec_runtime::audio_tokens_path(&s.dataset_dir, &digest)).await
}

async fn audio_frame_file(
    State(s): State<AppState>,
    Path((sha256, fft_size)): Path<(String, u32)>,
) -> Response {
    match frames_of(&sha256, fft_size) {
        Ok((digest, _)) => {
            processed_file(frames::audio_path(&s.dataset_dir, fft_size, &digest)).await
        }
        Err(refused) => refused,
    }
}

/// Whether the dataset has, or can now be given, the frames of this item.
async fn dataset_item_frames(
    State(s): State<AppState>,
    Path((dataset_id, item_id, fft_size)): Path<(String, String, u32)>,
) -> Response {
    let guard = s.dataset_lock.clone().read_owned().await;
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
    if let Err(error) = fahrstuhlmusik_song::spectral::preprocessing(fft_size) {
        return invalid_window(error);
    }
    let root = s.dataset_dir.clone();
    let adopted = tokio::task::spawn_blocking(move || {
        let _guard = guard;
        frames::adopt(&root, &dataset_id, fft_size, &item)
    })
    .await;
    match adopted {
        Ok(Ok(available)) => Json(serde_json::json!({ "available": available })).into_response(),
        Ok(Err(error)) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "FRAMES_STORE_FAILED",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "FRAMES_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

/// Frames made in the browser, for one manifest item made from `Source-Sha256`.
async fn put_dataset_frames(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path((dataset_id, item_id, fft_size)): Path<(String, String, u32)>,
    body: Body,
) -> Response {
    let Some(source) = headers.get("source-sha256").and_then(|v| v.to_str().ok()) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_FRAMES_UPLOAD",
            "Provide the Source-Sha256 header.",
        );
    };
    let source = source.to_owned();
    // Not held while the client sends.
    let item = {
        let _guard = s.dataset_lock.clone().read_owned().await;
        match token_item(&s.dataset_dir, &dataset_id, &item_id, &source).await {
            Ok(item) => item,
            Err(refused) => return refused,
        }
    };
    let bound = match fahrstuhlmusik_song::spectral::preprocessing(fft_size)
        .and_then(|preprocessing| frames::upload_bound(item.duration_ms, &preprocessing))
    {
        Ok(bound) => bound,
        Err(error) => return invalid_window(error),
    };
    let bytes = match to_bytes(body, bound).await {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "FRAMES_TOO_LARGE",
                format!("{error}"),
            )
        }
    };
    let guard = s.dataset_lock.clone().read_owned().await;
    // The dataset may have changed while the frames arrived.
    let item = match token_item(&s.dataset_dir, &dataset_id, &item_id, &source).await {
        Ok(item) => item,
        Err(refused) => return refused,
    };
    let root = s.dataset_dir.clone();
    let stored = tokio::task::spawn_blocking(move || {
        let _guard = guard;
        frames::store(&root, &dataset_id, fft_size, &item, &bytes)
    })
    .await;
    match stored {
        Ok(Ok(())) => StatusCode::CREATED.into_response(),
        Ok(Err(error)) => api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "INVALID_FRAMES",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "FRAMES_UPLOAD_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

/// Audio that no dataset declares, and what is left of its uploads. A declared
/// recording goes with its dataset.
async fn delete_audio(State(s): State<AppState>, Path(sha256): Path<String>) -> Response {
    s.tokenizing.cancel(&sha256.to_ascii_lowercase(), None);
    let guard = s.dataset_lock.clone().write_owned().await;
    let root = s.dataset_dir.clone();
    let removed = tokio::task::spawn_blocking(move || {
        let _guard = guard;
        dataset_ingest::remove_undeclared_audio(&root, &sha256)
    })
    .await;
    match removed {
        Ok(Ok(removed)) => Json(serde_json::json!({ "removed": removed })).into_response(),
        Ok(Err(error)) => api_error(
            StatusCode::BAD_REQUEST,
            "AUDIO_DELETE_FAILED",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "AUDIO_DELETE_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

async fn list_recordings(State(s): State<AppState>) -> Response {
    let guard = s.dataset_lock.clone().read_owned().await;
    let root = s.dataset_dir.clone();
    let listed = tokio::task::spawn_blocking(move || {
        let _guard = guard;
        dataset_ingest::stored_recordings(&root)
    })
    .await;
    match listed {
        Ok(Ok(recordings)) => Json(recordings).into_response(),
        Ok(Err(error)) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "RECORDING_LIST_FAILED",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "RECORDING_LIST_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

/// A recording and all that was made of it, asked for by the person.
async fn delete_recording(State(s): State<AppState>, Path(sha256): Path<String>) -> Response {
    let Ok(digest) = dataset_ingest::digest_key(&sha256) else {
        return invalid_digest();
    };
    s.tokenizing.cancel(&digest, None);
    let guard = s.dataset_lock.clone().write_owned().await;
    let root = s.dataset_dir.clone();
    let removed = tokio::task::spawn_blocking(move || {
        let _guard = guard;
        let datasets = dataset_ingest::declaring_datasets(&root, &digest)?;
        // A job that trains on one of them holds it.
        let _lease = match Lease::acquire(datasets.into_iter().map(Claim::Dataset)) {
            Ok(lease) => lease,
            Err(taken) => return Ok(Some(taken)),
        };
        dataset_ingest::remove_recording(&root, &digest)?;
        anyhow::Ok(None)
    })
    .await;
    match removed {
        Ok(Ok(None)) => StatusCode::NO_CONTENT.into_response(),
        Ok(Ok(Some(taken))) => claims::busy_response(taken),
        Ok(Err(error)) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "RECORDING_DELETE_FAILED",
            format!("{error:#}"),
        ),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "RECORDING_DELETE_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

/// Either what the server already holds of this audio, or a session to send it.
async fn create_audio_upload(State(s): State<AppState>, Path(sha256): Path<String>) -> Response {
    let _guard = s.dataset_lock.clone().read_owned().await;
    match dataset_ingest::stored_audio(&s.dataset_dir, &sha256).await {
        Ok(Some(facts)) => return Json(serde_json::json!({ "stored": facts })).into_response(),
        Ok(None) => {}
        Err(error) => {
            return api_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "EXISTING_AUDIO_OBJECT_INVALID",
                format!("{error:#}"),
            )
        }
    }
    match dataset_ingest::create_upload_session(&s.dataset_dir, &sha256).await {
        Ok(session) => (StatusCode::CREATED, Json(session)).into_response(),
        Err(error) => api_error(
            StatusCode::BAD_REQUEST,
            "UPLOAD_SESSION_CREATE_FAILED",
            format!("{error:#}"),
        ),
    }
}

async fn audio_upload_progress(
    State(s): State<AppState>,
    Path((sha256, upload_id)): Path<(String, String)>,
) -> Response {
    match dataset_ingest::upload_progress(&s.dataset_dir, &sha256, &upload_id).await {
        Ok(progress) => Json(progress).into_response(),
        Err(error) => api_error(
            StatusCode::NOT_FOUND,
            "UPLOAD_SESSION_UNAVAILABLE",
            format!("{error:#}"),
        ),
    }
}

async fn append_audio_upload_chunk(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path((sha256, upload_id)): Path<(String, String)>,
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
    match dataset_ingest::append_upload_chunk(&s.dataset_dir, &sha256, &upload_id, offset, bytes)
        .await
    {
        Ok(progress) => Json(progress).into_response(),
        Err(error) => {
            let status = match error.downcast_ref::<UploadRefused>() {
                Some(UploadRefused::Offset { .. } | UploadRefused::Busy) => StatusCode::CONFLICT,
                None => StatusCode::BAD_REQUEST,
            };
            api_error(status, "UPLOAD_CHUNK_FAILED", format!("{error:#}"))
        }
    }
}

async fn finalize_audio_upload(
    State(s): State<AppState>,
    Path((sha256, upload_id)): Path<(String, String)>,
) -> Response {
    let _guard = s.dataset_lock.clone().read_owned().await;
    match dataset_ingest::finalize_upload(&s.dataset_dir, &sha256, &upload_id).await {
        Ok(facts) => (StatusCode::CREATED, Json(facts)).into_response(),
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
        let state = crate::test_state(&root);
        // A client that announces a chunk and never sends it.
        let body = Body::from_stream(futures_util::stream::pending::<Result<Vec<u8>, String>>());
        let mut headers = HeaderMap::new();
        headers.insert("upload-offset", 0.into());
        let path = Path(("a".repeat(64), "u".to_owned()));
        let upload = tokio::spawn(append_audio_upload_chunk(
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

    #[tokio::test]
    async fn tokens_arriving_after_the_dataset_changed_are_not_kept() {
        let root = std::env::temp_dir().join(format!("late-tokens-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = crate::test_state(&root);
        std::fs::create_dir_all(root.join("manifests")).unwrap();
        let declare = |digest: &str| {
            let manifest = serde_json::json!({
                "manifest_version": 1, "dataset_id": "d", "description": "test",
                "items": [{"item_id": "i", "audio_sha256": digest, "duration_ms": 1000,
                    "sample_rate": 48000, "channels": 2, "split": "train",
                    "provenance": "test", "rights_basis": "test"}],
            });
            std::fs::write(root.join("manifests/d.json"), manifest.to_string()).unwrap();
        };
        let (sent, other) = ("a".repeat(64), "b".repeat(64));
        let store = |source: String| {
            let state = state.clone();
            async move {
                store_token_file(&state, "d".into(), "i", &source, b"tokens".to_vec())
                    .await
                    .status()
            }
        };
        // Declared with other audio meanwhile, then deleted.
        declare(&other);
        assert_eq!(store(sent.clone()).await, StatusCode::CONFLICT);
        std::fs::remove_file(root.join("manifests/d.json")).unwrap();
        assert_eq!(store(sent).await, StatusCode::NOT_FOUND);
        assert!(!root.join("codec-tokens").exists());
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn a_deleted_recording_leaves_its_datasets() {
        let root = std::env::temp_dir().join(format!("delete-recording-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = crate::test_state(&root);
        let (gone, kept) = ("a".repeat(64), "b".repeat(64));
        let item = |id: &str, digest: &str| {
            serde_json::json!({"item_id": id, "audio_sha256": digest, "duration_ms": 1000,
                "sample_rate": 48000, "channels": 2, "split": "train",
                "provenance": "test", "rights_basis": "test"})
        };
        let manifest: DatasetManifest = serde_json::from_value(serde_json::json!({
            "manifest_version": 1, "dataset_id": "d", "description": "test",
            "items": [item("one", &gone), item("two", &kept)],
        }))
        .unwrap();
        dataset_ingest::save_manifest(&root, &manifest)
            .await
            .unwrap();
        for digest in [&gone, &kept] {
            let folder = root.join("objects").join(&digest[..2]);
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::write(folder.join(digest), b"audio").unwrap();
        }
        let listed = dataset_ingest::stored_recordings(&root).unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].name.as_deref(), Some("one"));
        assert_eq!(listed[0].audio_bytes, Some(5));

        let delete = async |digest: &String| {
            delete_recording(State(state.clone()), Path(digest.clone()))
                .await
                .status()
        };
        assert_eq!(delete(&gone).await, StatusCode::NO_CONTENT);
        let left = dataset_ingest::load_manifest(&root, "d").await.unwrap();
        assert_eq!(left.items.len(), 1);
        assert!(!root.join("objects/aa").join(&gone).exists());
        // The last one takes the dataset with it.
        assert_eq!(delete(&kept).await, StatusCode::NO_CONTENT);
        assert!(dataset_ingest::stored_recordings(&root).unwrap().is_empty());
        assert!(!root.join("manifests/d.json").exists());
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn tokens_are_taken_for_their_own_item_only() {
        let root = std::env::temp_dir().join(format!("token-upload-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = crate::test_state(&root);
        let digest = "a".repeat(64);
        let manifest: DatasetManifest = serde_json::from_value(serde_json::json!({
            "manifest_version": 1, "dataset_id": "d", "description": "test",
            "items": [{"item_id": "i", "audio_sha256": digest, "duration_ms": 1000,
                "sample_rate": 48000, "channels": 2, "split": "train",
                "provenance": "test", "rights_basis": "test"}],
        }))
        .unwrap();
        dataset_ingest::save_manifest(&root, &manifest)
            .await
            .unwrap();
        let file = |samples| {
            let mut bytes = Vec::new();
            hmmly_codec_tokens::TokenFile {
                sample_count: samples,
                segments: vec![hmmly_codec_tokens::Segment {
                    scale: 1.0,
                    frames: vec![[1, 2, 3, 4]; 150],
                }],
            }
            .write(&mut bytes)
            .unwrap();
            bytes
        };
        let put = async |source: &str, version: &str, bytes: Vec<u8>| {
            let mut headers = HeaderMap::new();
            headers.insert("source-sha256", source.parse().unwrap());
            headers.insert("input-version", version.parse().unwrap());
            let path = Path(("d".to_owned(), "i".to_owned()));
            put_dataset_tokens(State(state.clone()), headers, path, Body::from(bytes))
                .await
                .status()
        };
        let other = "b".repeat(64);
        assert_eq!(
            put(&other, INPUT_VERSION, file(48_000)).await,
            StatusCode::CONFLICT
        );
        assert_eq!(
            put(&digest, "older", file(48_000)).await,
            StatusCode::CONFLICT
        );
        let cut = file(48_000)[..100].to_vec();
        let long = file(96_000);
        let large = vec![0; codec_runtime::token_file_bound(1000) + 1];
        for refused in [cut, long] {
            assert_eq!(
                put(&digest, INPUT_VERSION, refused).await,
                StatusCode::UNPROCESSABLE_ENTITY
            );
        }
        assert_eq!(
            put(&digest, INPUT_VERSION, large).await,
            StatusCode::PAYLOAD_TOO_LARGE
        );
        let status = dataset_ingest::dataset_status(&root, "d").await.unwrap();
        assert_eq!(status.missing_count, 1);
        assert_eq!(
            put(&digest, INPUT_VERSION, file(48_000)).await,
            StatusCode::CREATED
        );
        let status = dataset_ingest::dataset_status(&root, "d").await.unwrap();
        assert_eq!((status.missing_count, status.ingested_count), (0, 1));
        // With its tokens stored an item's audio is not read again: this one
        // does not even match its digest.
        let object = root.join("objects/aa");
        std::fs::create_dir_all(&object).unwrap();
        std::fs::write(object.join(&digest), b"not audio").unwrap();
        let path = Path(("d".to_owned(), "i".to_owned()));
        let answer = dataset_item_availability(State(state.clone()), path).await;
        assert_eq!(answer.status(), StatusCode::OK);
        let _ = std::fs::remove_dir_all(root);
    }
}
