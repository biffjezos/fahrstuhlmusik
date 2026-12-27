//! Audio uploads addressed by their SHA-256, and the datasets that declare them.
use crate::{
    audio_decode::{decode_to_pcm, DecodedAudioInfo},
    claims::{Claim, Lease},
    codec_runtime, digest,
};
use anyhow::{anyhow, Result};
use axum::body::Bytes;
use futures_util::{Stream, StreamExt};
use hmmly_dataset::{DatasetItem, DatasetManifest};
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

pub const UPLOAD_CHUNK_BYTES: usize = 4 * 1024 * 1024;
pub const UPLOAD_PROTOCOL_VERSION: u32 = 3;
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UploadSession {
    pub upload_version: u32,
    pub upload_id: String,
    pub audio_sha256: String,
    pub chunk_size: usize,
    pub offset: u64,
}

#[derive(Debug, Serialize)]
pub struct UploadProgress {
    pub upload_id: String,
    pub offset: u64,
    pub chunk_size: usize,
}

/// What the server read from a stored recording.
#[derive(Debug, Serialize)]
pub struct AudioFacts {
    pub audio_sha256: String,
    pub bytes: u64,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_ms: u64,
}

/// Why a chunk was not taken, where the client can do something about it.
#[derive(Debug)]
pub enum UploadRefused {
    /// The server expects another byte next.
    Offset { expected: u64 },
    /// Another request is using the session.
    Busy,
}

impl std::fmt::Display for UploadRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Offset { expected } => {
                write!(f, "Upload offset conflict: server expects byte {expected}.")
            }
            Self::Busy => write!(f, "Upload session is busy or locked."),
        }
    }
}

impl std::error::Error for UploadRefused {}

/// One request at a time uses an upload session. The claim lives in the server
/// process, so a restart leaves nothing behind.
fn lock_upload(dir: &Path) -> Result<Lease> {
    Lease::acquire([Claim::Upload(dir.to_owned())]).map_err(|_| UploadRefused::Busy.into())
}

/// The digest in the form it is stored under.
pub fn digest_key(sha256: &str) -> Result<String> {
    if !valid_sha256(sha256) {
        return Err(anyhow!("Invalid SHA-256 digest."));
    }
    Ok(sha256.to_ascii_lowercase())
}

fn object_key(digest: &str) -> String {
    format!("objects/{}/{}", &digest[..2], digest)
}

fn upload_dir(root: &Path, sha256: &str, upload_id: &str) -> Result<PathBuf> {
    if !valid_id(upload_id) {
        return Err(anyhow!("Invalid upload session identifier."));
    }
    Ok(root
        .join("uploads")
        .join(digest_key(sha256)?)
        .join(upload_id))
}

async fn read_upload_session(dir: &Path) -> Result<UploadSession> {
    let bytes = fs::read(dir.join("session.json")).await?;
    let session: UploadSession = serde_json::from_slice(&bytes)?;
    if session.upload_version != UPLOAD_PROTOCOL_VERSION || session.chunk_size != UPLOAD_CHUNK_BYTES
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

/// Create a durable, versioned upload session for the audio with this digest.
pub async fn create_upload_session(root: &Path, sha256: &str) -> Result<UploadSession> {
    let digest = digest_key(sha256)?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let upload_id = format!("upload-{}-{nonce}-{counter}", std::process::id());
    let dir = upload_dir(root, &digest, &upload_id)?;
    fs::create_dir_all(&dir).await?;
    let session = UploadSession {
        upload_version: UPLOAD_PROTOCOL_VERSION,
        upload_id,
        audio_sha256: digest,
        chunk_size: UPLOAD_CHUNK_BYTES,
        offset: 0,
    };
    if let Err(error) = write_upload_session(&dir, &session).await {
        let _ = fs::remove_dir_all(&dir).await;
        return Err(error);
    }
    Ok(session)
}

pub async fn upload_progress(root: &Path, sha256: &str, upload_id: &str) -> Result<UploadProgress> {
    let dir = upload_dir(root, sha256, upload_id)?;
    let _lock = lock_upload(&dir)?;
    let session = read_upload_session(&dir).await?;
    if !session.audio_sha256.eq_ignore_ascii_case(sha256) || session.upload_id != upload_id {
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
    })
}

/// Append exactly the next chunk. The persisted offset is the resume cursor.
pub async fn append_upload_chunk(
    root: &Path,
    sha256: &str,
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
    let dir = upload_dir(root, sha256, upload_id)?;
    let _lock = lock_upload(&dir)?;
    let mut session = read_upload_session(&dir).await?;
    if !session.audio_sha256.eq_ignore_ascii_case(sha256) || session.upload_id != upload_id {
        return Err(anyhow!("Upload session identity does not match request."));
    }
    if offset != session.offset {
        return Err(UploadRefused::Offset {
            expected: session.offset,
        }
        .into());
    }
    let next = session
        .offset
        .checked_add(bytes.len() as u64)
        .ok_or_else(|| anyhow!("Upload size overflow."))?;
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
    })
}

/// Finalize by streaming the staged bytes through the digest and audio checks
/// and the atomic content-addressed publication.
pub async fn finalize_upload(root: &Path, sha256: &str, upload_id: &str) -> Result<AudioFacts> {
    let dir = upload_dir(root, sha256, upload_id)?;
    let _lock = lock_upload(&dir)?;
    let session = read_upload_session(&dir).await?;
    if !session.audio_sha256.eq_ignore_ascii_case(sha256) || session.upload_id != upload_id {
        return Err(anyhow!("Upload session identity does not match request."));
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
    let facts = store_audio(stream, root, sha256).await?;
    fs::remove_dir_all(&dir).await?;
    Ok(facts)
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
pub(crate) fn temporary_path(parent: &Path) -> PathBuf {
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
    let path = path.to_owned();
    let digest = tokio::task::spawn_blocking(move || digest::sha256_file(&path)).await??;
    Ok(digest.eq_ignore_ascii_case(expected))
}

/// The stored object of this digest, rechecked, where there is one.
async fn verified_object(root: &Path, digest: &str) -> Result<Option<PathBuf>> {
    let path = root.join(object_key(digest));
    if !fs::try_exists(&path).await? {
        return Ok(None);
    }
    if !object_matches_digest(&path, digest).await? {
        return Err(anyhow!(
            "Existing content-addressed audio object failed SHA-256 verification."
        ));
    }
    Ok(Some(path))
}

/// What the server holds of this audio, where it holds it.
pub async fn stored_audio(root: &Path, sha256: &str) -> Result<Option<AudioFacts>> {
    let digest = digest_key(sha256)?;
    let Some(path) = verified_object(root, &digest).await? else {
        return Ok(None);
    };
    let bytes = fs::metadata(&path).await?.len();
    let (info, duration_ms) = tokio::task::spawn_blocking(move || describe_audio(&path)).await??;
    Ok(Some(AudioFacts {
        audio_sha256: digest,
        bytes,
        sample_rate: info.sample_rate,
        channels: info.channels,
        duration_ms,
    }))
}

/// Drop the stored audio of `digest` and what is left of its uploads. What was
/// made of it stays.
pub fn remove_audio(root: &Path, digest: &str) -> Result<()> {
    let digest = digest_key(digest)?;
    remove_uploads(root, &digest)?;
    remove_file_if_present(&root.join(object_key(&digest)))
}

/// Where the server holds the audio `sha256`, if it does.
pub fn audio_path(root: &Path, sha256: &str) -> Result<PathBuf> {
    let path = root.join(object_key(&digest_key(sha256)?));
    if !path.is_file() {
        return Err(anyhow!("The server does not hold this recording."));
    }
    Ok(path)
}

/// Reuse a previously ingested content-addressed object for another dataset item.
/// The source digest and declared audio metadata are rechecked before a dataset receipt is written.
pub async fn reuse_existing_object(
    root: &Path,
    dataset_id: &str,
    item: &DatasetItem,
) -> Result<Option<IngestReceipt>> {
    if !valid_id(dataset_id) || !valid_id(&item.item_id) {
        return Err(anyhow!("Invalid dataset or item identity."));
    }
    let digest = digest_key(&item.audio_sha256)?;
    let Some(object_path) = verified_object(root, &digest).await? else {
        return Ok(None);
    };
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
        object_key: object_key(&digest),
        audio_sha256: digest,
        bytes,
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

/// Remove one recording and what is left of its uploads, unless a dataset
/// declares it. Nothing may be storing or reusing audio meanwhile: the caller
/// holds the dataset lock for writing. Says whether it is gone.
pub fn remove_undeclared_audio(root: &Path, sha256: &str) -> Result<bool> {
    let digest = digest_key(sha256)?;
    let declared = stored_manifests(root)?.iter().any(|(_, stored)| {
        stored
            .items
            .iter()
            .any(|item| item.audio_sha256.eq_ignore_ascii_case(&digest))
    });
    if declared {
        return Ok(false);
    }
    remove_audio_tokens(root, &sha256.to_ascii_lowercase())?;
    remove_uploads(root, &digest)?;
    match std::fs::remove_file(root.join(object_key(&digest))) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error.into()),
        _ => Ok(true),
    }
}

/// Every stored manifest with its file's name. A manifest that cannot be read
/// is an error: it may declare audio that would otherwise be removed.
fn stored_manifests(root: &Path) -> Result<Vec<(String, DatasetManifest)>> {
    let directory = root.join("manifests");
    let mut manifests = Vec::new();
    if !directory.try_exists()? {
        return Ok(manifests);
    }
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        manifests.push((
            entry.file_name().to_string_lossy().into_owned(),
            std::fs::read(entry.path())
                .map_err(anyhow::Error::from)
                .and_then(|bytes| Ok(serde_json::from_slice(&bytes)?))
                .map_err(|error| {
                    anyhow!(
                        "Cannot read {}; no audio was removed: {error}",
                        entry.path().display()
                    )
                })?,
        ));
    }
    Ok(manifests)
}

fn remove_uploads(root: &Path, digest: &str) -> Result<()> {
    match std::fs::remove_dir_all(root.join("uploads").join(digest)) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error.into()),
        _ => Ok(()),
    }
}

/// Tokens and frames kept by the audio they were made from go with that audio;
/// a dataset keeps its own.
fn remove_audio_tokens(root: &Path, digest: &str) -> Result<()> {
    let mut made = vec![crate::codec_runtime::audio_tokens_path(root, digest)];
    match std::fs::read_dir(crate::frames::audio_root(root)) {
        Ok(windows) => {
            for window in windows {
                made.push(window?.path().join(format!("{digest}.f32")));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    for path in made {
        match std::fs::remove_file(path) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error.into()),
            _ => {}
        }
    }
    Ok(())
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
    for (file, stored) in stored_manifests(root)? {
        let own = file == own_file;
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
        remove_audio_tokens(root, &digest)?;
        remove_uploads(root, &digest)?;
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
const PER_DATASET_DIRS: [&str; 3] = ["records", "training-examples", "codec-tokens"];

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

/// What the server holds of one recording. It keeps no file names: `name` is
/// the item of a dataset that declares the audio.
#[derive(Debug, Default, Serialize)]
pub struct StoredRecording {
    pub sha256: String,
    pub name: Option<String>,
    pub audio_bytes: Option<u64>,
    pub token_bytes: Option<u64>,
    pub frames: Vec<u32>,
    pub datasets: Vec<String>,
}

/// The entries of a folder that may not exist yet.
fn entries(folder: &Path) -> Result<Vec<std::fs::DirEntry>> {
    match std::fs::read_dir(folder) {
        Ok(found) => Ok(found.collect::<std::io::Result<_>>()?),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error.into()),
    }
}

/// The digest a file is named by, with or without an extension.
fn named_digest(entry: &std::fs::DirEntry) -> Option<String> {
    let name = entry.file_name().into_string().ok()?;
    let stem = name.split('.').next()?;
    (name.len() < 70 && valid_sha256(stem)).then(|| stem.to_ascii_lowercase())
}

/// Every recording the server holds anything of, by the SHA-256 of its audio.
pub fn stored_recordings(root: &Path) -> Result<Vec<StoredRecording>> {
    let mut found = std::collections::BTreeMap::<String, StoredRecording>::new();
    for folder in entries(&root.join("objects"))? {
        for entry in entries(&folder.path())? {
            if let Some(digest) = named_digest(&entry) {
                found.entry(digest).or_default().audio_bytes = Some(entry.metadata()?.len());
            }
        }
    }
    let tokens = root
        .join("audio-tokens")
        .join(hmmly_ml_audio::codec::INPUT_VERSION);
    for entry in entries(&tokens)? {
        if let Some(digest) = named_digest(&entry) {
            found.entry(digest).or_default().token_bytes = Some(entry.metadata()?.len());
        }
    }
    for window in entries(&crate::frames::audio_root(root))? {
        let Ok(fft) = window.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        for entry in entries(&window.path())? {
            if let Some(digest) = named_digest(&entry) {
                found.entry(digest).or_default().frames.push(fft);
            }
        }
    }
    for (_, manifest) in stored_manifests(root)? {
        for item in &manifest.items {
            let recording = found
                .entry(item.audio_sha256.to_ascii_lowercase())
                .or_default();
            recording.name.get_or_insert_with(|| item.item_id.clone());
            recording.datasets.push(manifest.dataset_id.clone());
            // Tokens sent for a dataset are kept by it only.
            if recording.token_bytes.is_none() {
                recording.token_bytes =
                    codec_runtime::item_token_bytes(root, &manifest.dataset_id, &item.item_id);
            }
        }
    }
    Ok(found
        .into_iter()
        .map(|(sha256, recording)| StoredRecording {
            sha256,
            ..recording
        })
        .collect())
}

/// The datasets that declare the audio `digest`.
pub fn declaring_datasets(root: &Path, digest: &str) -> Result<Vec<String>> {
    Ok(stored_manifests(root)?
        .into_iter()
        .filter(|(_, manifest)| {
            let mut items = manifest.items.iter();
            items.any(|item| item.audio_sha256.eq_ignore_ascii_case(digest))
        })
        .map(|(_, manifest)| manifest.dataset_id)
        .collect())
}

/// Remove a recording and everything made of it, from every dataset too; one
/// it was the only recording of is deleted. The caller holds the dataset lock
/// for writing and the claims of [`declaring_datasets`].
pub fn remove_recording(root: &Path, sha256: &str) -> Result<()> {
    let digest = digest_key(sha256)?;
    for dataset_id in declaring_datasets(root, &digest)? {
        let mut manifest = read_manifest_file(root, &dataset_id)?;
        let (gone, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut manifest.items)
            .into_iter()
            .partition(|item| item.audio_sha256.eq_ignore_ascii_case(&digest));
        if kept.is_empty() {
            delete_dataset(root, &dataset_id)?;
            continue;
        }
        for item in &gone {
            remove_file_if_present(
                &root
                    .join("records")
                    .join(&dataset_id)
                    .join(format!("{}.json", item.item_id)),
            )?;
            codec_runtime::remove_item_tokens(root, &dataset_id, item)?;
        }
        manifest.items = kept;
        let path = root.join("manifests").join(format!("{dataset_id}.json"));
        let temporary = temporary_path(&root.join("manifests"));
        std::fs::write(&temporary, serde_json::to_vec_pretty(&manifest)?)?;
        std::fs::rename(temporary, path)?;
    }
    remove_audio_tokens(root, &digest)?;
    remove_uploads(root, &digest)?;
    remove_file_if_present(&root.join(object_key(&digest)))
}

pub(crate) fn remove_file_if_present(path: &Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error.into()),
        _ => Ok(()),
    }
}

/// Every stored manifest.
pub fn manifests(root: &Path) -> Result<Vec<DatasetManifest>> {
    Ok(stored_manifests(root)?
        .into_iter()
        .map(|(_, manifest)| manifest)
        .collect())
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
    purge_old_audio_tokens(root)?;
    purge_tokenized_audio(root)
}

/// Audio whose tokens are made is not kept, that of an earlier build neither.
fn purge_tokenized_audio(root: &Path) -> Result<()> {
    for folder in entries(&root.join("objects"))? {
        for entry in entries(&folder.path())? {
            let Some(digest) = named_digest(&entry) else {
                continue;
            };
            if codec_runtime::has_audio_tokens(root, &digest) {
                remove_audio(root, &digest)?;
            }
        }
    }
    Ok(())
}

/// Tokens kept by their audio are removed with it only for the current version
/// of the preprocessing: those of others are of no use and go.
fn purge_old_audio_tokens(root: &Path) -> Result<()> {
    let entries = match std::fs::read_dir(root.join("audio-tokens")) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    for entry in entries {
        let entry = entry?;
        if entry.file_name() != hmmly_ml_audio::codec::INPUT_VERSION {
            std::fs::remove_dir_all(entry.path())?;
        }
    }
    Ok(())
}

/// Decode the whole recording once: what it is, and how long.
fn describe_audio(path: &Path) -> Result<(DecodedAudioInfo, u64)> {
    let decoded_path = path.with_extension(format!(
        "{}.validated-audio.pcm",
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let decoded = decode_to_pcm(path, &decoded_path);
    let _ = std::fs::remove_file(&decoded_path);
    let info = decoded?;
    if info.sample_rate == 0 || info.frames == 0 {
        return Err(anyhow!("The file holds no audio."));
    }
    let duration_ms = (info.frames.saturating_mul(1000) / u64::from(info.sample_rate)).max(1);
    Ok((info, duration_ms))
}

fn validate_audio(path: &Path, item: &DatasetItem) -> Result<u64> {
    let (info, duration_ms) = describe_audio(path)?;
    if info.sample_rate != item.sample_rate || info.channels != item.channels {
        return Err(anyhow!("Audio metadata mismatch: manifest declares {} Hz / {} channels, file contains {} Hz / {} channels.",
            item.sample_rate, item.channels, info.sample_rate, info.channels));
    }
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
        // Tokens are what training reads: with them the audio, which may
        // never have been sent, is not looked at.
        let tokenized = codec_runtime::has_tokens(root, dataset_id, &item);
        if tokenized {
            ingested_count += 1;
        }
        let status = match fs::read(&receipt_path).await {
            _ if tokenized => "tokenized",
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

/// Stream bytes to a temporary file, check their digest, read the audio, then
/// atomically publish the object.
pub async fn store_audio(
    bytes: impl Stream<Item = std::io::Result<Bytes>>,
    root: &Path,
    sha256: &str,
) -> Result<AudioFacts> {
    let expected = digest_key(sha256)?;
    let staging = root.join("staging");
    fs::create_dir_all(&staging).await?;
    let temp = temporary_path(&staging);
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .await?;
    let mut stream = std::pin::pin!(bytes);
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
    let digest = digest::hex(&hasher.finalize());
    if digest != expected {
        let _ = fs::remove_file(&temp).await;
        return Err(anyhow!("SHA-256 mismatch: received {digest}."));
    }
    let staged = temp.clone();
    let described = tokio::task::spawn_blocking(move || describe_audio(&staged)).await?;
    let (info, duration_ms) = match described {
        Ok(value) => value,
        Err(error) => {
            let _ = fs::remove_file(&temp).await;
            return Err(error);
        }
    };
    let object_path = root.join(object_key(&digest));
    if let Some(parent) = object_path.parent() {
        fs::create_dir_all(parent).await?;
    }
    if fs::try_exists(&object_path).await? {
        fs::remove_file(&temp).await?;
    } else if let Err(error) = fs::rename(&temp, &object_path).await {
        let _ = fs::remove_file(&temp).await;
        return Err(error.into());
    }
    Ok(AudioFacts {
        audio_sha256: digest,
        bytes: total,
        sample_rate: info.sample_rate,
        channels: info.channels,
        duration_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hmmly_dataset::{DatasetSplit, DATASET_MANIFEST_VERSION};
    use std::collections::BTreeMap;

    fn one_chunk(bytes: Vec<u8>) -> impl Stream<Item = std::io::Result<Bytes>> {
        futures_util::stream::iter([Ok(Bytes::from(bytes))])
    }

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
            metadata: BTreeMap::new(),
        }
    }
    #[test]
    fn tokens_of_other_preprocessing_versions_are_purged_at_start() {
        let root = std::env::temp_dir().join(format!("old-tokens-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let current = crate::codec_runtime::audio_tokens_path(&root, &"a".repeat(64));
        let old = root
            .join("audio-tokens/earlier")
            .join("a".repeat(64) + ".fsc");
        for path in [&current, &old] {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"tokens").unwrap();
        }
        purge_unowned_data(&root).unwrap();
        assert!(current.is_file());
        assert!(!old.parent().unwrap().exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_path_like_ids() {
        assert!(!valid_id("../outside"));
        assert!(!valid_id(".."));
        assert!(!valid_id(""));
        assert!(valid_id("fahrstuhlmusik_01.recording"));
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
        let digest = digest::hex(&Sha256::digest(&source));
        let session = create_upload_session(&root, &digest).await.unwrap();
        let first = Bytes::copy_from_slice(&source[..128]);
        let progress = append_upload_chunk(&root, &digest, &session.upload_id, 0, first)
            .await
            .unwrap();
        assert_eq!(progress.offset, 128);
        let wrong = Bytes::from_static(b"wrong offset");
        assert!(
            append_upload_chunk(&root, &digest, &session.upload_id, 0, wrong)
                .await
                .is_err()
        );
        let progress = upload_progress(&root, &digest, &session.upload_id)
            .await
            .unwrap();
        assert_eq!(progress.offset, 128);
        let rest = Bytes::copy_from_slice(&source[128..]);
        let progress = append_upload_chunk(&root, &digest, &session.upload_id, 128, rest)
            .await
            .unwrap();
        assert_eq!(progress.offset, source.len() as u64);
        let facts = finalize_upload(&root, &digest, &session.upload_id)
            .await
            .unwrap();
        assert_eq!(facts.bytes, source.len() as u64);
        assert_eq!(facts.audio_sha256, digest);
        assert_eq!(
            (facts.sample_rate, facts.channels, facts.duration_ms),
            (8000, 1, 1000)
        );
        assert!(upload_progress(&root, &digest, &session.upload_id)
            .await
            .is_err());
        assert!(stored_audio(&root, &digest).await.unwrap().is_some());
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
        let digest = digest::hex(&Sha256::digest(&bytes));
        let item = fixture_item(digest.clone());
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
        store_audio(one_chunk(bytes.clone()), &root, &digest)
            .await
            .unwrap();
        let receipt = reuse_existing_object(&root, "fixture-set", &declared)
            .await
            .unwrap()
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
        assert!(store_audio(one_chunk(bytes), &root, &"0".repeat(64))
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
        let digest = digest::hex(&Sha256::digest(b"verified audio bytes"));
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
    fn undeclared_audio_and_its_uploads_can_be_removed() {
        let root = std::env::temp_dir().join(format!("remove-audio-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (declared, loose) = ("a".repeat(64), "b".repeat(64));
        for (digest, object) in [(&declared, "objects/aa"), (&loose, "objects/bb")] {
            write_file(&root, &format!("{object}/{digest}"), b"x");
            write_file(
                &root,
                &format!("uploads/{digest}/upload-1/payload.part"),
                b"x",
            );
        }
        // Before there is any manifest directory at all.
        let never_stored = "c".repeat(64);
        assert!(remove_undeclared_audio(&root, &never_stored).unwrap());
        write_file(
            &root,
            "manifests/first.json",
            test_manifest("first", &[declared.as_str()])
                .to_string()
                .as_bytes(),
        );
        assert!(!remove_undeclared_audio(&root, &declared).unwrap());
        assert!(remove_undeclared_audio(&root, &loose).unwrap());
        assert!(root.join(format!("objects/aa/{declared}")).exists());
        assert!(!root.join(format!("objects/bb/{loose}")).exists());
        assert!(!root.join(format!("uploads/{loose}")).exists());
        assert!(remove_undeclared_audio(&root, "..").is_err());
        // Deleting the dataset takes what was left of the uploads with it.
        delete_dataset(&root, "first").unwrap();
        assert!(!root.join(format!("uploads/{declared}")).exists());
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

    #[test]
    fn a_start_drops_the_audio_that_has_its_tokens() {
        let root = std::env::temp_dir().join(format!("purge-tokenized-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (done, waiting) = ("a".repeat(64), "b".repeat(64));
        for digest in [&done, &waiting] {
            let object = root.join(object_key(digest));
            std::fs::create_dir_all(object.parent().unwrap()).unwrap();
            std::fs::write(object, b"audio").unwrap();
        }
        let tokens = codec_runtime::audio_tokens_path(&root, &done);
        std::fs::create_dir_all(tokens.parent().unwrap()).unwrap();
        std::fs::write(&tokens, b"tokens").unwrap();
        purge_unowned_data(&root).unwrap();
        assert!(!root.join(object_key(&done)).exists());
        assert!(root.join(object_key(&waiting)).exists());
        assert!(tokens.exists());
        let _ = std::fs::remove_dir_all(root);
    }
}
