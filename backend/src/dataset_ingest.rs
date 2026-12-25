//! Manifest-bound streaming WAV ingestion with SHA-256 verification.
use crate::{
    audio_decode::decode_to_float_wav,
    dataset_manifest::{DatasetItem, DatasetManifest},
};
use anyhow::{anyhow, Result};
use axum::body::{Body, Bytes};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::{
    fs,
    io::{AsyncReadExt, AsyncWriteExt},
};

pub const MAX_AUDIO_BYTES: u64 = 512 * 1024 * 1024;
pub const UPLOAD_CHUNK_BYTES: usize = 4 * 1024 * 1024;
pub const UPLOAD_PROTOCOL_VERSION: u32 = 1;
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UploadSession {
    pub upload_version: u32,
    pub upload_id: String,
    pub dataset_id: String,
    pub item_id: String,
    pub expected_sha256: String,
    pub chunk_size: usize,
    pub offset: u64,
    pub max_bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct UploadProgress {
    pub upload_id: String,
    pub offset: u64,
    pub chunk_size: usize,
    pub max_bytes: u64,
}

struct UploadLock(PathBuf);
impl Drop for UploadLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

async fn lock_upload(dir: &Path) -> Result<UploadLock> {
    let path = dir.join(".lock");
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .await
    {
        Ok(mut file) => {
            file.write_all(std::process::id().to_string().as_bytes())
                .await?;
            file.sync_all().await?;
            Ok(UploadLock(path))
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            // Recover abandoned locks after a process restart. On Linux, a
            // live owner has a /proc entry; empty/unknown locks remain busy.
            if let Ok(owner) = fs::read_to_string(&path).await {
                if let Ok(pid) = owner.parse::<u32>() {
                    if !Path::new("/proc").join(pid.to_string()).exists() {
                        let _ = fs::remove_file(&path).await;
                        let mut file = fs::OpenOptions::new()
                            .write(true)
                            .create_new(true)
                            .open(&path)
                            .await?;
                        file.write_all(std::process::id().to_string().as_bytes())
                            .await?;
                        file.sync_all().await?;
                        return Ok(UploadLock(path));
                    }
                }
            }
            Err(anyhow!("Upload session is busy or locked."))
        }
        Err(error) => Err(error.into()),
    }
}

fn upload_dir(root: &Path, dataset_id: &str, item_id: &str, upload_id: &str) -> Result<PathBuf> {
    if !valid_id(dataset_id) || !valid_id(item_id) || !valid_id(upload_id) {
        return Err(anyhow!("Invalid upload session identifier."));
    }
    Ok(root
        .join("uploads")
        .join(dataset_id)
        .join(item_id)
        .join(upload_id))
}

async fn read_upload_session(dir: &Path) -> Result<UploadSession> {
    let bytes = fs::read(dir.join("session.json")).await?;
    let session: UploadSession = serde_json::from_slice(&bytes)?;
    if session.upload_version != UPLOAD_PROTOCOL_VERSION
        || session.chunk_size != UPLOAD_CHUNK_BYTES
        || session.offset > session.max_bytes
        || session.max_bytes > MAX_AUDIO_BYTES
    {
        return Err(anyhow!(
            "Stored upload session metadata is invalid or unsupported."
        ));
    }
    Ok(session)
}

async fn write_upload_session(dir: &Path, session: &UploadSession) -> Result<()> {
    let temp = temporary_path(dir);
    fs::write(&temp, serde_json::to_vec_pretty(session)?).await?;
    fs::rename(temp, dir.join("session.json")).await?;
    Ok(())
}

/// Create a durable, versioned upload session bound to a validated manifest item.
pub async fn create_upload_session(
    root: &Path,
    dataset_id: &str,
    item: &DatasetItem,
) -> Result<UploadSession> {
    if !valid_id(dataset_id) || !valid_id(&item.item_id) || !valid_sha256(&item.audio_sha256) {
        return Err(anyhow!("Invalid dataset item identity or digest."));
    }
    let dir_parent = root.join("uploads").join(dataset_id).join(&item.item_id);
    fs::create_dir_all(&dir_parent).await?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let upload_id = format!("upload-{}-{nonce}-{counter}", std::process::id());
    let dir = upload_dir(root, dataset_id, &item.item_id, &upload_id)?;
    fs::create_dir(&dir).await?;
    let session = UploadSession {
        upload_version: UPLOAD_PROTOCOL_VERSION,
        upload_id,
        dataset_id: dataset_id.to_owned(),
        item_id: item.item_id.clone(),
        expected_sha256: item.audio_sha256.to_ascii_lowercase(),
        chunk_size: UPLOAD_CHUNK_BYTES,
        offset: 0,
        max_bytes: MAX_AUDIO_BYTES,
    };
    if let Err(error) = write_upload_session(&dir, &session).await {
        let _ = fs::remove_dir_all(&dir).await;
        return Err(error);
    }
    Ok(session)
}

pub async fn upload_progress(
    root: &Path,
    dataset_id: &str,
    item_id: &str,
    upload_id: &str,
) -> Result<UploadProgress> {
    let dir = upload_dir(root, dataset_id, item_id, upload_id)?;
    let _lock = lock_upload(&dir).await?;
    let session = read_upload_session(&dir).await?;
    if session.dataset_id != dataset_id
        || session.item_id != item_id
        || session.upload_id != upload_id
    {
        return Err(anyhow!("Upload session identity does not match request."));
    }
    let part = dir.join("payload.part");
    let actual = fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
    if actual < session.offset {
        return Err(anyhow!(
            "Upload staging file is shorter than its committed offset."
        ));
    }
    Ok(UploadProgress {
        upload_id: upload_id.to_owned(),
        offset: session.offset,
        chunk_size: session.chunk_size,
        max_bytes: session.max_bytes,
    })
}

/// Append exactly the next chunk. The persisted offset is the resume cursor.
pub async fn append_upload_chunk(
    root: &Path,
    dataset_id: &str,
    item_id: &str,
    upload_id: &str,
    offset: u64,
    bytes: Bytes,
) -> Result<UploadProgress> {
    if bytes.is_empty() || bytes.len() > UPLOAD_CHUNK_BYTES {
        return Err(anyhow!(
            "Chunk must contain 1..{} bytes.",
            UPLOAD_CHUNK_BYTES
        ));
    }
    let dir = upload_dir(root, dataset_id, item_id, upload_id)?;
    let _lock = lock_upload(&dir).await?;
    let mut session = read_upload_session(&dir).await?;
    if session.dataset_id != dataset_id
        || session.item_id != item_id
        || session.upload_id != upload_id
    {
        return Err(anyhow!("Upload session identity does not match request."));
    }
    if offset != session.offset {
        return Err(anyhow!(
            "Upload offset conflict: server expects byte {}.",
            session.offset
        ));
    }
    let next = session
        .offset
        .checked_add(bytes.len() as u64)
        .ok_or_else(|| anyhow!("Upload size overflow."))?;
    if next > session.max_bytes {
        return Err(anyhow!("Upload exceeds the 512 MiB per-item limit."));
    }
    let part = dir.join("payload.part");
    let existing = fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
    if existing < session.offset {
        return Err(anyhow!(
            "Upload staging file is shorter than its committed offset; session requires recovery."
        ));
    }
    if existing > session.offset {
        let file = fs::OpenOptions::new().write(true).open(&part).await?;
        file.set_len(session.offset).await?;
    }
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&part)
        .await?;
    file.write_all(&bytes).await?;
    file.flush().await?;
    file.sync_all().await?;
    session.offset = next;
    write_upload_session(&dir, &session).await?;
    Ok(UploadProgress {
        upload_id: upload_id.to_owned(),
        offset: session.offset,
        chunk_size: session.chunk_size,
        max_bytes: session.max_bytes,
    })
}

/// Finalize by streaming the staged bytes through the exact same digest/WAV
/// validation and atomic content-addressed publication path as one-shot uploads.
pub async fn finalize_upload(
    root: &Path,
    dataset_id: &str,
    item_id: &str,
    upload_id: &str,
    item: &DatasetItem,
) -> Result<IngestReceipt> {
    let dir = upload_dir(root, dataset_id, item_id, upload_id)?;
    let _lock = lock_upload(&dir).await?;
    let session = read_upload_session(&dir).await?;
    if session.dataset_id != dataset_id
        || session.item_id != item_id
        || session.upload_id != upload_id
        || !session
            .expected_sha256
            .eq_ignore_ascii_case(&item.audio_sha256)
    {
        return Err(anyhow!(
            "Upload session does not match the registered manifest item."
        ));
    }
    if session.offset == 0 {
        return Err(anyhow!("Cannot finalize an empty upload session."));
    }
    let part = dir.join("payload.part");
    let staged_bytes = fs::metadata(&part).await?.len();
    if staged_bytes < session.offset {
        return Err(anyhow!(
            "Upload staging file is shorter than its committed offset."
        ));
    }
    if staged_bytes > session.offset {
        let repair = fs::OpenOptions::new().write(true).open(&part).await?;
        repair.set_len(session.offset).await?;
    }
    let file = fs::File::open(&part).await?;
    let stream = futures_util::stream::try_unfold(file, |mut file| async move {
        let mut buffer = vec![0u8; 64 * 1024];
        let read = file.read(&mut buffer).await?;
        if read == 0 {
            Ok::<Option<(Bytes, fs::File)>, std::io::Error>(None)
        } else {
            buffer.truncate(read);
            Ok::<Option<(Bytes, fs::File)>, std::io::Error>(Some((Bytes::from(buffer), file)))
        }
    });
    let receipt = ingest(Body::from_stream(stream), root, dataset_id, item).await?;
    fs::remove_dir_all(&dir).await?;
    Ok(receipt)
}

#[derive(Debug, Serialize, Deserialize)]
pub struct IngestReceipt {
    pub dataset_id: String,
    pub item_id: String,
    pub audio_sha256: String,
    pub bytes: u64,
    pub object_key: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_ms: u64,
}
fn valid_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value != "."
        && value != ".."
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}
fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}
fn hex_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn temporary_path(parent: &Path) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(
        ".upload-{}-{nonce}-{counter}.tmp",
        std::process::id()
    ))
}

/// Validate and persist a manifest for later upload association.
pub async fn save_manifest(root: &Path, manifest: &DatasetManifest) -> Result<()> {
    manifest.validate().map_err(|e| anyhow!(e))?;
    let dir = root.join("manifests");
    fs::create_dir_all(&dir).await?;
    let temp = temporary_path(&dir);
    fs::write(&temp, serde_json::to_vec_pretty(manifest)?).await?;
    fs::rename(temp, dir.join(format!("{}.json", manifest.dataset_id))).await?;
    Ok(())
}

pub async fn load_manifest(root: &Path, dataset_id: &str) -> Result<DatasetManifest> {
    if !valid_id(dataset_id) {
        return Err(anyhow!("Invalid dataset identifier."));
    }
    let path = root.join("manifests").join(format!("{dataset_id}.json"));
    let bytes = fs::read(path).await.map_err(|e| {
        anyhow!("Dataset manifest not found; submit it to POST /datasets/validate first: {e}")
    })?;
    let manifest: DatasetManifest = serde_json::from_slice(&bytes)?;
    manifest
        .validate()
        .map_err(|e| anyhow!("Stored dataset manifest is invalid: {e}"))?;
    if manifest.dataset_id != dataset_id {
        return Err(anyhow!(
            "Stored manifest dataset ID does not match request."
        ));
    }
    Ok(manifest)
}

pub async fn load_manifest_item(
    root: &Path,
    dataset_id: &str,
    item_id: &str,
) -> Result<DatasetItem> {
    if !valid_id(item_id) {
        return Err(anyhow!("Invalid dataset item identifier."));
    }
    load_manifest(root, dataset_id)
        .await?
        .items
        .into_iter()
        .find(|item| item.item_id == item_id)
        .ok_or_else(|| anyhow!("Item '{item_id}' is not declared in the dataset manifest."))
}

async fn object_matches_digest(path: &Path, expected: &str) -> Result<bool> {
    let mut file = fs::File::open(path).await?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).await?;
        if read == 0 {
            break;
        }
        hasher.update(buffer.get(..read).unwrap_or_default());
    }
    Ok(hex_digest(&hasher.finalize()).eq_ignore_ascii_case(expected))
}

/// Reuse a previously ingested content-addressed object for another dataset item.
/// The source digest and declared audio metadata are rechecked before a dataset receipt is written.
pub async fn reuse_existing_object(
    root: &Path,
    dataset_id: &str,
    item: &DatasetItem,
) -> Result<Option<IngestReceipt>> {
    if !valid_id(dataset_id) || !valid_id(&item.item_id) || !valid_sha256(&item.audio_sha256) {
        return Err(anyhow!("Invalid dataset or item identity."));
    }
    let digest = item.audio_sha256.to_ascii_lowercase();
    let object_key = format!("objects/{}/{}", &digest[..2], digest);
    let object_path = root.join(&object_key);
    if !fs::try_exists(&object_path).await? {
        return Ok(None);
    }
    if !object_matches_digest(&object_path, &digest).await? {
        return Err(anyhow!(
            "Existing content-addressed audio object failed SHA-256 verification."
        ));
    }
    let path_for_validation = object_path.clone();
    let item_for_validation = item.clone();
    let duration_ms = tokio::task::spawn_blocking(move || {
        validate_audio(&path_for_validation, &item_for_validation)
    })
    .await??;
    let bytes = fs::metadata(&object_path).await?.len();
    let receipt = IngestReceipt {
        dataset_id: dataset_id.to_owned(),
        item_id: item.item_id.clone(),
        audio_sha256: digest,
        bytes,
        object_key,
        sample_rate: item.sample_rate,
        channels: item.channels,
        duration_ms,
    };
    let records_dir = root.join("records").join(dataset_id);
    fs::create_dir_all(&records_dir).await?;
    let temp = temporary_path(&records_dir);
    fs::write(&temp, serde_json::to_vec_pretty(&receipt)?).await?;
    fs::rename(&temp, records_dir.join(format!("{}.json", item.item_id))).await?;
    Ok(Some(receipt))
}

fn read_manifest_file(root: &Path, dataset_id: &str) -> Result<DatasetManifest> {
    if !valid_id(dataset_id) {
        return Err(anyhow!("Invalid dataset identifier."));
    }
    let path = root.join("manifests").join(format!("{dataset_id}.json"));
    let manifest: DatasetManifest = serde_json::from_slice(&std::fs::read(path)?)?;
    manifest.validate().map_err(|e| anyhow!(e))?;
    if manifest.dataset_id != dataset_id {
        return Err(anyhow!(
            "Stored manifest dataset ID does not match request."
        ));
    }
    Ok(manifest)
}

/// Remove the source audio of the items of `manifest`, which may be older than
/// the stored one of its dataset. Audio that another dataset declares is kept,
/// and so is that of items added to this one since. Nothing may be storing or
/// reusing audio meanwhile: the caller holds the dataset lock for writing.
/// Token objects and packed examples are untouched.
pub fn remove_unshared_sources(root: &Path, manifest: &DatasetManifest) -> Result<usize> {
    let digest = |item: &DatasetItem| item.audio_sha256.to_ascii_lowercase();
    let covered: std::collections::HashSet<_> = manifest
        .items
        .iter()
        .map(|item| (item.item_id.as_str(), digest(item)))
        .collect();
    let own_file = format!("{}.json", manifest.dataset_id);
    let mut kept = std::collections::HashSet::new();
    for entry in std::fs::read_dir(root.join("manifests"))? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let own = entry.file_name().to_string_lossy() == own_file;
        // A manifest that cannot be read may share audio, so nothing is removed.
        let stored: DatasetManifest = std::fs::read(entry.path())
            .map_err(anyhow::Error::from)
            .and_then(|bytes| Ok(serde_json::from_slice(&bytes)?))
            .map_err(|error| {
                anyhow!(
                    "Cannot read {}; no audio was removed: {error}",
                    entry.path().display()
                )
            })?;
        for item in &stored.items {
            if !(own && covered.contains(&(item.item_id.as_str(), digest(item)))) {
                kept.insert(digest(item));
            }
        }
    }
    let mut removed = 0usize;
    for item in &manifest.items {
        let digest = digest(item);
        if kept.contains(&digest) {
            continue;
        }
        match std::fs::remove_file(root.join("objects").join(&digest[..2]).join(&digest)) {
            Ok(()) => removed += 1,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(removed)
}

fn remove_dir_if_present(path: &Path) -> Result<()> {
    match std::fs::remove_dir_all(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error.into()),
        _ => Ok(()),
    }
}

/// Directories holding one subdirectory per dataset.
const PER_DATASET_DIRS: [&str; 4] = ["records", "uploads", "training-examples", "codec-tokens"];

#[derive(Debug, Serialize)]
pub struct DeletedDataset {
    pub dataset_id: String,
    pub removed_source_objects: usize,
}

/// Delete a dataset and everything derived from it. Source audio that another
/// dataset declares is kept. The manifest goes last so a failed delete can be
/// repeated.
pub fn delete_dataset(root: &Path, dataset_id: &str) -> Result<DeletedDataset> {
    let manifest = read_manifest_file(root, dataset_id)?;
    let removed_source_objects = remove_unshared_sources(root, &manifest)?;
    for directory in PER_DATASET_DIRS {
        remove_dir_if_present(&root.join(directory).join(dataset_id))?;
    }
    std::fs::remove_file(root.join("manifests").join(format!("{dataset_id}.json")))?;
    Ok(DeletedDataset {
        dataset_id: dataset_id.to_owned(),
        removed_source_objects,
    })
}

/// Remove data that belongs to no dataset, so that deleting datasets could
/// never reach it: interrupted temporary files and the shared audio copies,
/// window indexes and token objects. Call only before serving requests.
pub fn purge_unowned_data(root: &Path) -> Result<()> {
    for directory in [
        "canonical",
        "examples",
        "codecs",
        "staging",
        "codec-staging",
        "codec-input-staging",
        "preprocessing-staging",
    ] {
        remove_dir_if_present(&root.join(directory))?;
    }
    Ok(())
}

#[cfg(test)]
fn validate_wav(path: &Path, item: &DatasetItem) -> Result<u64> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| anyhow!("Audio must be a readable WAV file: {e}"))?;
    let spec = reader.spec();
    if spec.sample_rate != item.sample_rate || spec.channels != item.channels {
        return Err(anyhow!("WAV metadata mismatch: manifest declares {} Hz / {} channels, file contains {} Hz / {} channels.",
            item.sample_rate, item.channels, spec.sample_rate, spec.channels));
    }

    // Validate the actual sample payload, not just the RIFF header. This
    // catches truncated/corrupt data and non-finite floating-point samples.
    let sample_count = match spec.sample_format {
        hound::SampleFormat::Int if matches!(spec.bits_per_sample, 8 | 16 | 24 | 32) => {
            let mut count = 0u64;
            for sample in reader.samples::<i32>() {
                sample.map_err(|e| anyhow!("WAV contains invalid PCM sample data: {e}"))?;
                count += 1;
            }
            count
        }
        hound::SampleFormat::Float if spec.bits_per_sample == 32 => {
            let mut count = 0u64;
            for sample in reader.samples::<f32>() {
                let value = sample
                    .map_err(|e| anyhow!("WAV contains invalid floating-point sample data: {e}"))?;
                if !value.is_finite() {
                    return Err(anyhow!("WAV contains a non-finite floating-point sample."));
                }
                count += 1;
            }
            count
        }
        _ => {
            return Err(anyhow!(
                "Unsupported WAV encoding: expected 8/16/24/32-bit PCM or 32-bit IEEE float."
            ))
        }
    };
    if sample_count == 0 || sample_count % spec.channels as u64 != 0 {
        return Err(anyhow!(
            "WAV sample payload is empty or does not contain complete channel frames."
        ));
    }
    let frame_count = sample_count / spec.channels as u64;
    let duration_ms = frame_count.saturating_mul(1000) / spec.sample_rate as u64;
    if duration_ms.abs_diff(item.duration_ms) > 100 {
        return Err(anyhow!("WAV duration mismatch: manifest declares {} ms, file contains approximately {} ms (100 ms tolerance).",
            item.duration_ms, duration_ms));
    }
    Ok(duration_ms)
}

fn validate_audio(path: &Path, item: &DatasetItem) -> Result<u64> {
    let decoded_path = path.with_extension("validated-audio.wav");
    let decoded = decode_to_float_wav(path, &decoded_path);
    let _ = std::fs::remove_file(&decoded_path);
    let info = decoded?;
    if info.sample_rate != item.sample_rate || info.channels != item.channels {
        return Err(anyhow!("Audio metadata mismatch: manifest declares {} Hz / {} channels, file contains {} Hz / {} channels.",
            item.sample_rate, item.channels, info.sample_rate, info.channels));
    }
    let duration_ms = info.frames.saturating_mul(1000) / info.sample_rate as u64;
    if duration_ms.abs_diff(item.duration_ms) > 100 {
        return Err(anyhow!("Audio duration mismatch: manifest declares {} ms, file contains approximately {} ms (100 ms tolerance).",
            item.duration_ms, duration_ms));
    }
    Ok(duration_ms)
}

#[derive(Debug, Serialize)]
pub struct DatasetItemStatus {
    pub item_id: String,
    pub split: String,
    pub expected_sha256: String,
    pub status: String,
    pub bytes: Option<u64>,
    pub object_key: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct DatasetStatus {
    pub dataset_id: String,
    pub item_count: usize,
    pub ingested_count: usize,
    pub missing_count: usize,
    pub items: Vec<DatasetItemStatus>,
}

/// Report ingestion state from the validated manifest and durable receipts.
/// Receipt paths and object keys are checked rather than trusted from disk.
pub async fn dataset_status(root: &Path, dataset_id: &str) -> Result<DatasetStatus> {
    if !valid_id(dataset_id) {
        return Err(anyhow!("Invalid dataset identifier."));
    }
    let manifest_path = root.join("manifests").join(format!("{dataset_id}.json"));
    let bytes = fs::read(manifest_path)
        .await
        .map_err(|e| anyhow!("Dataset manifest not found: {e}"))?;
    let manifest: DatasetManifest = serde_json::from_slice(&bytes)?;
    manifest
        .validate()
        .map_err(|e| anyhow!("Stored dataset manifest is invalid: {e}"))?;
    if manifest.dataset_id != dataset_id {
        return Err(anyhow!(
            "Stored manifest dataset ID does not match request."
        ));
    }

    let mut items = Vec::with_capacity(manifest.items.len());
    let mut ingested_count = 0usize;
    for item in manifest.items {
        let receipt_path = root
            .join("records")
            .join(dataset_id)
            .join(format!("{}.json", item.item_id));
        let status = match fs::read(&receipt_path).await {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => "missing",
            Err(_) => "receipt_unreadable",
            Ok(data) => match serde_json::from_slice::<IngestReceipt>(&data) {
                Err(_) => "receipt_invalid",
                Ok(receipt) => {
                    let expected_key = format!(
                        "objects/{}/{}",
                        &item.audio_sha256[..2],
                        item.audio_sha256.to_ascii_lowercase()
                    );
                    if receipt.dataset_id != dataset_id
                        || receipt.item_id != item.item_id
                        || !receipt
                            .audio_sha256
                            .eq_ignore_ascii_case(&item.audio_sha256)
                        || receipt.object_key != expected_key
                    {
                        "receipt_mismatch"
                    } else {
                        let object_path = root.join(&expected_key);
                        if !fs::try_exists(&object_path).await.unwrap_or(false) {
                            "object_missing"
                        } else {
                            match object_matches_digest(&object_path, &item.audio_sha256).await {
                                Ok(true) => {
                                    ingested_count += 1;
                                    "ingested"
                                }
                                Ok(false) => "object_corrupt",
                                Err(_) => "object_unreadable",
                            }
                        }
                    }
                }
            },
        };
        let (bytes, object_key) = if status == "ingested" {
            let receipt: IngestReceipt = serde_json::from_slice(&fs::read(&receipt_path).await?)?;
            (Some(receipt.bytes), Some(receipt.object_key))
        } else {
            (None, None)
        };
        items.push(DatasetItemStatus {
            item_id: item.item_id,
            split: format!("{:?}", item.split).to_lowercase(),
            expected_sha256: item.audio_sha256,
            status: status.to_owned(),
            bytes,
            object_key,
        });
    }
    let item_count = items.len();
    Ok(DatasetStatus {
        dataset_id: dataset_id.to_owned(),
        item_count,
        ingested_count,
        missing_count: item_count - ingested_count,
        items,
    })
}

/// Stream bytes to a temporary file, verify manifest digest and WAV metadata,
/// decode/validate its audio stream, then atomically publish the object and receipt.
pub async fn ingest(
    body: Body,
    root: &Path,
    dataset_id: &str,
    item: &DatasetItem,
) -> Result<IngestReceipt> {
    if !valid_id(dataset_id) || !valid_id(&item.item_id) {
        return Err(anyhow!("Invalid dataset or item ID."));
    }
    if !valid_sha256(&item.audio_sha256) {
        return Err(anyhow!("Manifest item has an invalid SHA-256 digest."));
    }
    let staging = root.join("staging");
    fs::create_dir_all(&staging).await?;
    let temp = temporary_path(&staging);
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .await?;
    let mut stream = body.into_data_stream();
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    while let Some(chunk) = stream.next().await {
        let chunk = match chunk {
            Ok(bytes) => bytes,
            Err(error) => {
                drop(file);
                let _ = fs::remove_file(&temp).await;
                return Err(anyhow!("Upload stream failed: {error}"));
            }
        };
        total = total.saturating_add(chunk.len() as u64);
        if total > MAX_AUDIO_BYTES {
            drop(file);
            let _ = fs::remove_file(&temp).await;
            return Err(anyhow!("Audio upload exceeds the 512 MiB per-item limit."));
        }
        hasher.update(&chunk);
        if let Err(error) = file.write_all(&chunk).await {
            drop(file);
            let _ = fs::remove_file(&temp).await;
            return Err(error.into());
        }
    }
    if total == 0 {
        drop(file);
        let _ = fs::remove_file(&temp).await;
        return Err(anyhow!("Audio upload is empty."));
    }
    file.flush().await?;
    file.sync_all().await?;
    drop(file);
    let digest = hex_digest(&hasher.finalize());
    if !digest.eq_ignore_ascii_case(&item.audio_sha256) {
        let _ = fs::remove_file(&temp).await;
        return Err(anyhow!(
            "SHA-256 mismatch with the registered manifest item (received {digest})."
        ));
    }
    let duration_ms = match validate_audio(&temp, item) {
        Ok(value) => value,
        Err(error) => {
            let _ = fs::remove_file(&temp).await;
            return Err(error);
        }
    };
    let object_key = format!("objects/{}/{}", &digest[..2], digest);
    let object_path = root.join(&object_key);
    if let Some(parent) = object_path.parent() {
        fs::create_dir_all(parent).await?;
    }
    if fs::try_exists(&object_path).await? {
        fs::remove_file(&temp).await?;
    } else if let Err(error) = fs::rename(&temp, &object_path).await {
        let _ = fs::remove_file(&temp).await;
        return Err(error.into());
    }
    let receipt = IngestReceipt {
        dataset_id: dataset_id.to_owned(),
        item_id: item.item_id.clone(),
        audio_sha256: digest,
        bytes: total,
        object_key,
        sample_rate: item.sample_rate,
        channels: item.channels,
        duration_ms,
    };

    // Persist the dataset-to-object association atomically. The object itself is
    // content-addressed, so a failed receipt write can be safely retried.
    let records_dir = root.join("records").join(dataset_id);
    fs::create_dir_all(&records_dir).await?;
    let receipt_temp = temporary_path(&records_dir);
    let mut receipt_file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&receipt_temp)
        .await?;
    receipt_file
        .write_all(&serde_json::to_vec_pretty(&receipt)?)
        .await?;
    receipt_file.flush().await?;
    receipt_file.sync_all().await?;
    drop(receipt_file);
    if let Err(error) = fs::rename(
        &receipt_temp,
        records_dir.join(format!("{}.json", item.item_id)),
    )
    .await
    {
        let _ = fs::remove_file(&receipt_temp).await;
        return Err(error.into());
    }
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset_manifest::{DatasetSplit, DATASET_MANIFEST_VERSION};
    use std::collections::HashMap;

    fn fixture_item(digest: String) -> DatasetItem {
        DatasetItem {
            item_id: "wav-fixture".into(),
            audio_sha256: digest,
            duration_ms: 1000,
            sample_rate: 8000,
            channels: 1,
            split: DatasetSplit::Train,
            provenance: "Test fixture".into(),
            rights_basis: "Synthetic test audio".into(),
            metadata: HashMap::new(),
        }
    }
    #[test]
    fn rejects_path_like_ids() {
        assert!(!valid_id("../outside"));
        assert!(!valid_id(".."));
        assert!(!valid_id(""));
        assert!(valid_id("fahrstuhlmusik_01.recording"));
    }
    #[test]
    fn rejects_non_finite_float_wav_samples() {
        let root = std::env::temp_dir().join(format!(
            "fahrstuhlmusik-invalid-wav-{}-{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("non-finite.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 8000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(&path, spec).unwrap();
        for index in 0..8000 {
            writer
                .write_sample(if index == 17 { f32::NAN } else { 0.0 })
                .unwrap();
        }
        writer.finalize().unwrap();
        let item = fixture_item("a".repeat(64));
        assert!(validate_wav(&path, &item)
            .unwrap_err()
            .to_string()
            .contains("non-finite"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn resumable_upload_appends_at_offsets_and_finalizes_through_ingest() {
        let root = std::env::temp_dir().join(format!(
            "fahrstuhlmusik-resume-{}-{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).await.unwrap();
        let wav_path = root.join("source.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 8000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
        for index in 0..8000 {
            writer.write_sample((index % 127) as i16).unwrap();
        }
        writer.finalize().unwrap();
        let source = fs::read(&wav_path).await.unwrap();
        let digest = hex_digest(&Sha256::digest(&source));
        let item = fixture_item(digest.clone());
        let session = create_upload_session(&root, "fixture-set", &item)
            .await
            .unwrap();
        let first = Bytes::copy_from_slice(&source[..128]);
        let progress = append_upload_chunk(
            &root,
            "fixture-set",
            &item.item_id,
            &session.upload_id,
            0,
            first,
        )
        .await
        .unwrap();
        assert_eq!(progress.offset, 128);
        assert!(append_upload_chunk(
            &root,
            "fixture-set",
            &item.item_id,
            &session.upload_id,
            0,
            Bytes::from_static(b"wrong offset")
        )
        .await
        .is_err());
        let progress = upload_progress(&root, "fixture-set", &item.item_id, &session.upload_id)
            .await
            .unwrap();
        assert_eq!(progress.offset, 128);
        let rest = Bytes::copy_from_slice(&source[128..]);
        let progress = append_upload_chunk(
            &root,
            "fixture-set",
            &item.item_id,
            &session.upload_id,
            128,
            rest,
        )
        .await
        .unwrap();
        assert_eq!(progress.offset, source.len() as u64);
        let receipt = finalize_upload(
            &root,
            "fixture-set",
            &item.item_id,
            &session.upload_id,
            &item,
        )
        .await
        .unwrap();
        assert_eq!(receipt.bytes, source.len() as u64);
        assert_eq!(receipt.audio_sha256, digest);
        assert!(
            upload_progress(&root, "fixture-set", &item.item_id, &session.upload_id)
                .await
                .is_err()
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn validates_sha256_header() {
        assert!(valid_sha256(&"a".repeat(64)));
        assert!(!valid_sha256("abc"));
        assert!(!valid_sha256(&"g".repeat(64)));
    }
    #[tokio::test]
    async fn requires_manifest_item_and_checks_digest_and_wav_metadata() {
        let root = std::env::temp_dir().join(format!(
            "fahrstuhlmusik-ingest-{}-{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).await.unwrap();
        let wav_path = root.join("fixture.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 8000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
        for _ in 0..8000 {
            writer.write_sample(0i16).unwrap();
        }
        writer.finalize().unwrap();
        let bytes = fs::read(&wav_path).await.unwrap();
        let digest = hex_digest(&Sha256::digest(&bytes));
        let item = fixture_item(digest);
        let manifest = DatasetManifest {
            manifest_version: DATASET_MANIFEST_VERSION,
            dataset_id: "fixture-set".into(),
            description: "synthetic WAV ingestion test".into(),
            items: vec![
                item.clone(),
                DatasetItem {
                    item_id: "validation".into(),
                    audio_sha256: "b".repeat(64),
                    split: DatasetSplit::Validation,
                    ..item.clone()
                },
                DatasetItem {
                    item_id: "test".into(),
                    audio_sha256: "c".repeat(64),
                    split: DatasetSplit::Test,
                    ..item.clone()
                },
            ],
        };
        // Upload and status APIs require a previously validated, persisted manifest.
        save_manifest(&root, &manifest).await.unwrap();
        let declared = load_manifest_item(&root, "fixture-set", "wav-fixture")
            .await
            .unwrap();
        let receipt = ingest(Body::from(bytes.clone()), &root, "fixture-set", &declared)
            .await
            .unwrap();
        assert_eq!(receipt.bytes, bytes.len() as u64);
        assert!(root.join(&receipt.object_key).exists());
        let receipt_path = root.join("records/fixture-set/wav-fixture.json");
        let stored: IngestReceipt =
            serde_json::from_slice(&fs::read(receipt_path).await.unwrap()).unwrap();
        assert_eq!(stored.audio_sha256, receipt.audio_sha256);
        assert_eq!(stored.object_key, receipt.object_key);
        let status = dataset_status(&root, "fixture-set").await.unwrap();
        assert_eq!(status.ingested_count, 1);
        assert_eq!(status.missing_count, 2);
        assert_eq!(
            status
                .items
                .iter()
                .find(|x| x.item_id == "wav-fixture")
                .unwrap()
                .status,
            "ingested"
        );
        let bad = DatasetItem {
            audio_sha256: "0".repeat(64),
            ..item.clone()
        };
        assert!(ingest(Body::from(bytes), &root, "fixture-set", &bad)
            .await
            .is_err());
        let _ = fs::remove_dir_all(root).await;
    }
    #[tokio::test]
    async fn object_integrity_check_detects_corruption() {
        let root = std::env::temp_dir().join(format!(
            "fahrstuhlmusik-object-check-{}-{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).await.unwrap();
        let path = root.join("object.wav");
        fs::write(&path, b"verified audio bytes").await.unwrap();
        let digest = hex_digest(&Sha256::digest(b"verified audio bytes"));
        assert!(object_matches_digest(&path, &digest).await.unwrap());
        fs::write(&path, b"corrupted audio bytes").await.unwrap();
        assert!(!object_matches_digest(&path, &digest).await.unwrap());
        let _ = fs::remove_dir_all(root).await;
    }

    #[tokio::test]
    async fn persists_and_loads_manifest_items() {
        let root = std::env::temp_dir().join(format!(
            "fahrstuhlmusik-manifest-{}-{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let item = fixture_item("a".repeat(64));
        let manifest = DatasetManifest {
            manifest_version: DATASET_MANIFEST_VERSION,
            dataset_id: "fixture-set".into(),
            description: "fixture".into(),
            items: vec![
                item.clone(),
                DatasetItem {
                    item_id: "validation".into(),
                    audio_sha256: "b".repeat(64),
                    split: DatasetSplit::Validation,
                    ..item.clone()
                },
                DatasetItem {
                    item_id: "test".into(),
                    audio_sha256: "c".repeat(64),
                    split: DatasetSplit::Test,
                    ..item.clone()
                },
            ],
        };
        save_manifest(&root, &manifest).await.unwrap();
        let loaded = load_manifest_item(&root, "fixture-set", "wav-fixture")
            .await
            .unwrap();
        assert_eq!(loaded, item);
        assert!(load_manifest_item(&root, "fixture-set", "unknown")
            .await
            .is_err());
        let _ = fs::remove_dir_all(root).await;
    }

    fn test_manifest(dataset_id: &str, digests: &[&str]) -> serde_json::Value {
        let items: Vec<_> = digests
            .iter()
            .enumerate()
            .map(|(index, digest)| {
                serde_json::json!({
                    "item_id": format!("item-{index}"), "audio_path": format!("item-{index}.wav"),
                    "audio_sha256": digest, "split": "train", "sample_rate": 48000, "channels": 2,
                    "duration_ms": 1000, "provenance": "test", "rights_basis": "test"
                })
            })
            .collect();
        serde_json::json!({"manifest_version": 1, "dataset_id": dataset_id, "description": "test", "items": items})
    }

    fn write_file(root: &Path, relative: &str, bytes: &[u8]) {
        let path = root.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn deleting_a_dataset_keeps_only_what_other_datasets_use() {
        let root = std::env::temp_dir().join(format!("delete-dataset-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (shared, own) = ("a".repeat(64), "b".repeat(64));
        for (id, digests) in [
            ("first", vec![shared.as_str(), own.as_str()]),
            ("second", vec![shared.as_str()]),
        ] {
            write_file(
                &root,
                &format!("manifests/{id}.json"),
                test_manifest(id, &digests).to_string().as_bytes(),
            );
            for directory in PER_DATASET_DIRS {
                write_file(&root, &format!("{directory}/{id}/file"), b"x");
            }
        }
        write_file(&root, &format!("objects/aa/{shared}"), b"x");
        write_file(&root, &format!("objects/bb/{own}"), b"x");

        let deleted = delete_dataset(&root, "first").unwrap();

        assert_eq!(deleted.removed_source_objects, 1);
        assert!(root.join(format!("objects/aa/{shared}")).exists());
        assert!(!root.join(format!("objects/bb/{own}")).exists());
        assert!(!root.join("manifests/first.json").exists());
        assert!(root.join("manifests/second.json").exists());
        for directory in PER_DATASET_DIRS {
            assert!(!root.join(directory).join("first").exists());
            assert!(root.join(directory).join("second").exists());
        }
        assert!(delete_dataset(&root, "first").is_err());
        assert!(delete_dataset(&root, "..").is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_finished_job_removes_only_the_audio_it_trained_on() {
        let root = std::env::temp_dir().join(format!("trained-sources-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let [trained, shared, twice, added] = ["a", "b", "c", "d"].map(|c| c.repeat(64));
        let job = test_manifest("first", &[&trained, &shared, &twice]);
        // Since the job began a track was added, and one it trains on again.
        let now = test_manifest("first", &[&trained, &shared, &twice, &added, &twice]);
        let other = test_manifest("second", &[&shared]);
        write_file(&root, "manifests/first.json", now.to_string().as_bytes());
        write_file(&root, "manifests/second.json", other.to_string().as_bytes());
        let object = |digest: &str| format!("objects/{}/{digest}", &digest[..2]);
        for digest in [&trained, &shared, &twice, &added] {
            write_file(&root, &object(digest), b"x");
        }

        let job = serde_json::from_value(job).unwrap();
        assert_eq!(remove_unshared_sources(&root, &job).unwrap(), 1);

        assert!(!root.join(object(&trained)).exists());
        for digest in [&shared, &twice, &added] {
            assert!(root.join(object(digest)).exists(), "{digest}");
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_unreadable_manifest_stops_deletion() {
        let root = std::env::temp_dir().join(format!("delete-unreadable-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let digest = "a".repeat(64);
        write_file(
            &root,
            "manifests/first.json",
            test_manifest("first", &[digest.as_str()])
                .to_string()
                .as_bytes(),
        );
        write_file(&root, "manifests/damaged.json", b"{");
        write_file(&root, &format!("objects/aa/{digest}"), b"x");
        assert!(delete_dataset(&root, "first").is_err());
        let first = serde_json::from_value(test_manifest("first", &[digest.as_str()])).unwrap();
        assert!(remove_unshared_sources(&root, &first).is_err());
        assert!(root.join(format!("objects/aa/{digest}")).exists());
        assert!(root.join("manifests/first.json").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn purge_removes_unowned_data_only() {
        let root = std::env::temp_dir().join(format!("purge-unowned-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for file in [
            "canonical/v/objects/aa/x.wav",
            "codecs/c/objects/aa/x.fsc",
            "preprocessing-staging/x.wav",
            "objects/aa/x",
            "codec-tokens/first/x.fsc",
            "training-examples/first/x.jsonl",
        ] {
            write_file(&root, file, b"x");
        }
        purge_unowned_data(&root).unwrap();
        for gone in ["canonical", "codecs", "preprocessing-staging"] {
            assert!(!root.join(gone).exists());
        }
        for kept in [
            "objects/aa/x",
            "codec-tokens/first/x.fsc",
            "training-examples/first/x.jsonl",
        ] {
            assert!(root.join(kept).exists());
        }
        std::fs::remove_dir_all(root).unwrap();
    }
}
