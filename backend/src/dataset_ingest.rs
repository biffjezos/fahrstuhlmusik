//! Manifest-bound streaming WAV ingestion with SHA-256 verification.
use crate::dataset_manifest::{DatasetItem, DatasetManifest};
use anyhow::{anyhow, Result};
use axum::body::Body;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{path::{Path, PathBuf}, sync::atomic::{AtomicU64, Ordering}, time::{SystemTime, UNIX_EPOCH}};
use tokio::{fs, io::{AsyncReadExt, AsyncWriteExt}};

pub const MAX_AUDIO_BYTES: u64 = 512 * 1024 * 1024;
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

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
    !value.is_empty() && value.len() <= 128 && value != "." && value != ".."
        && value.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}
fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}
fn hex_digest(bytes: &[u8]) -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() }
fn temporary_path(parent: &Path) -> PathBuf {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".upload-{}-{nonce}-{counter}.tmp", std::process::id()))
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

pub async fn load_manifest_item(root: &Path, dataset_id: &str, item_id: &str) -> Result<DatasetItem> {
    if !valid_id(dataset_id) || !valid_id(item_id) {
        return Err(anyhow!("Invalid dataset or item identifier."));
    }
    let path = root.join("manifests").join(format!("{dataset_id}.json"));
    let bytes = fs::read(path).await.map_err(|e| anyhow!("Dataset manifest not found; submit it to POST /datasets/validate first: {e}"))?;
    let manifest: DatasetManifest = serde_json::from_slice(&bytes)?;
    manifest.validate().map_err(|e| anyhow!("Stored dataset manifest is invalid: {e}"))?;
    if manifest.dataset_id != dataset_id { return Err(anyhow!("Stored manifest dataset ID does not match request.")); }
    manifest.items.into_iter().find(|item| item.item_id == item_id)
        .ok_or_else(|| anyhow!("Item '{item_id}' is not declared in the dataset manifest."))
}

async fn object_matches_digest(path: &Path, expected: &str) -> Result<bool> {
    let mut file = fs::File::open(path).await?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).await?;
        if read == 0 { break; }
        hasher.update(&buffer[..read]);
    }
    Ok(hex_digest(&hasher.finalize()).eq_ignore_ascii_case(expected))
}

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
                let value = sample.map_err(|e| anyhow!("WAV contains invalid floating-point sample data: {e}"))?;
                if !value.is_finite() {
                    return Err(anyhow!("WAV contains a non-finite floating-point sample."));
                }
                count += 1;
            }
            count
        }
        _ => return Err(anyhow!("Unsupported WAV encoding: expected 8/16/24/32-bit PCM or 32-bit IEEE float.")),
    };
    if sample_count == 0 || sample_count % spec.channels as u64 != 0 {
        return Err(anyhow!("WAV sample payload is empty or does not contain complete channel frames."));
    }
    let frame_count = sample_count / spec.channels as u64;
    let duration_ms = frame_count.saturating_mul(1000) / spec.sample_rate as u64;
    if duration_ms.abs_diff(item.duration_ms) > 100 {
        return Err(anyhow!("WAV duration mismatch: manifest declares {} ms, file contains approximately {} ms (100 ms tolerance).",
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
    if !valid_id(dataset_id) { return Err(anyhow!("Invalid dataset identifier.")); }
    let manifest_path = root.join("manifests").join(format!("{dataset_id}.json"));
    let bytes = fs::read(manifest_path).await
        .map_err(|e| anyhow!("Dataset manifest not found: {e}"))?;
    let manifest: DatasetManifest = serde_json::from_slice(&bytes)?;
    manifest.validate().map_err(|e| anyhow!("Stored dataset manifest is invalid: {e}"))?;
    if manifest.dataset_id != dataset_id { return Err(anyhow!("Stored manifest dataset ID does not match request.")); }

    let mut items = Vec::with_capacity(manifest.items.len());
    let mut ingested_count = 0usize;
    for item in manifest.items {
        let receipt_path = root.join("records").join(dataset_id).join(format!("{}.json", item.item_id));
        let status = match fs::read(&receipt_path).await {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => "missing",
            Err(_) => "receipt_unreadable",
            Ok(data) => match serde_json::from_slice::<IngestReceipt>(&data) {
                Err(_) => "receipt_invalid",
                Ok(receipt) => {
                    let expected_key = format!("objects/{}/{}", &item.audio_sha256[..2], item.audio_sha256.to_ascii_lowercase());
                    if receipt.dataset_id != dataset_id || receipt.item_id != item.item_id
                        || !receipt.audio_sha256.eq_ignore_ascii_case(&item.audio_sha256)
                        || receipt.object_key != expected_key {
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
            }
        };
        let (bytes, object_key) = if status == "ingested" {
            let receipt: IngestReceipt = serde_json::from_slice(&fs::read(&receipt_path).await?)?;
            (Some(receipt.bytes), Some(receipt.object_key))
        } else { (None, None) };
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
/// then atomically publish the content-addressed object and item receipt.
pub async fn ingest(body: Body, root: &Path, dataset_id: &str, item: &DatasetItem) -> Result<IngestReceipt> {
    if !valid_id(dataset_id) || !valid_id(&item.item_id) { return Err(anyhow!("Invalid dataset or item ID.")); }
    if !valid_sha256(&item.audio_sha256) { return Err(anyhow!("Manifest item has an invalid SHA-256 digest.")); }
    let staging = root.join("staging");
    fs::create_dir_all(&staging).await?;
    let temp = temporary_path(&staging);
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&temp).await?;
    let mut stream = body.into_data_stream();
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    while let Some(chunk) = stream.next().await {
        let chunk = match chunk {
            Ok(bytes) => bytes,
            Err(error) => {
                drop(file); let _ = fs::remove_file(&temp).await;
                return Err(anyhow!("Upload stream failed: {error}"));
            }
        };
        total = total.saturating_add(chunk.len() as u64);
        if total > MAX_AUDIO_BYTES {
            drop(file); let _ = fs::remove_file(&temp).await;
            return Err(anyhow!("Audio upload exceeds the 512 MiB per-item limit."));
        }
        hasher.update(&chunk);
        if let Err(error) = file.write_all(&chunk).await {
            drop(file); let _ = fs::remove_file(&temp).await;
            return Err(error.into());
        }
    }
    if total == 0 {
        drop(file); let _ = fs::remove_file(&temp).await;
        return Err(anyhow!("Audio upload is empty."));
    }
    file.flush().await?;
    file.sync_all().await?;
    drop(file);
    let digest = hex_digest(&hasher.finalize());
    if !digest.eq_ignore_ascii_case(&item.audio_sha256) {
        let _ = fs::remove_file(&temp).await;
        return Err(anyhow!("SHA-256 mismatch with the registered manifest item (received {digest})."));
    }
    let duration_ms = match validate_wav(&temp, item) {
        Ok(value) => value,
        Err(error) => { let _ = fs::remove_file(&temp).await; return Err(error); }
    };
    let object_key = format!("objects/{}/{}", &digest[..2], digest);
    let object_path = root.join(&object_key);
    if let Some(parent) = object_path.parent() { fs::create_dir_all(parent).await?; }
    if fs::try_exists(&object_path).await? { fs::remove_file(&temp).await?; }
    else if let Err(error) = fs::rename(&temp, &object_path).await {
        let _ = fs::remove_file(&temp).await; return Err(error.into());
    }
    let receipt = IngestReceipt {
        dataset_id: dataset_id.to_owned(), item_id: item.item_id.clone(), audio_sha256: digest,
        bytes: total, object_key, sample_rate: item.sample_rate, channels: item.channels, duration_ms,
    };

    // Persist the dataset-to-object association atomically. The object itself is
    // content-addressed, so a failed receipt write can be safely retried.
    let records_dir = root.join("records").join(dataset_id);
    fs::create_dir_all(&records_dir).await?;
    let receipt_temp = temporary_path(&records_dir);
    let mut receipt_file = fs::OpenOptions::new()
        .write(true).create_new(true).open(&receipt_temp).await?;
    receipt_file.write_all(&serde_json::to_vec_pretty(&receipt)?).await?;
    receipt_file.flush().await?;
    receipt_file.sync_all().await?;
    drop(receipt_file);
    if let Err(error) = fs::rename(&receipt_temp, records_dir.join(format!("{}.json", item.item_id))).await {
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
        DatasetItem { item_id:"wav-fixture".into(), audio_sha256:digest, duration_ms:1000,
            sample_rate:8000, channels:1, split:DatasetSplit::Train,
            provenance:"Test fixture".into(), rights_basis:"Synthetic test audio".into(), metadata:HashMap::new() }
    }
    #[test] fn rejects_path_like_ids() {
        assert!(!valid_id("../outside")); assert!(!valid_id("..")); assert!(!valid_id(""));
        assert!(valid_id("trip-hop_01.recording"));
    }
    #[test] fn rejects_non_finite_float_wav_samples() {
        let root = std::env::temp_dir().join(format!("fahrstuhlmusik-invalid-wav-{}-{}",std::process::id(),TEMP_COUNTER.fetch_add(1,Ordering::Relaxed)));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("non-finite.wav");
        let spec = hound::WavSpec { channels:1, sample_rate:8000, bits_per_sample:32, sample_format:hound::SampleFormat::Float };
        let mut writer = hound::WavWriter::create(&path, spec).unwrap();
        for index in 0..8000 {
            writer.write_sample(if index == 17 { f32::NAN } else { 0.0 }).unwrap();
        }
        writer.finalize().unwrap();
        let item = fixture_item("a".repeat(64));
        assert!(validate_wav(&path, &item).unwrap_err().to_string().contains("non-finite"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test] fn validates_sha256_header() {
        assert!(valid_sha256(&"a".repeat(64))); assert!(!valid_sha256("abc"));
        assert!(!valid_sha256(&"g".repeat(64)));
    }
    #[tokio::test] async fn requires_manifest_item_and_checks_digest_and_wav_metadata() {
        let root = std::env::temp_dir().join(format!("fahrstuhlmusik-ingest-{}-{}",std::process::id(),TEMP_COUNTER.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir_all(&root).await.unwrap();
        let wav_path=root.join("fixture.wav");
        let spec=hound::WavSpec { channels:1, sample_rate:8000, bits_per_sample:16, sample_format:hound::SampleFormat::Int };
        let mut writer=hound::WavWriter::create(&wav_path,spec).unwrap();
        for _ in 0..8000 { writer.write_sample(0i16).unwrap(); }
        writer.finalize().unwrap();
        let bytes=fs::read(&wav_path).await.unwrap();
        let digest=hex_digest(&Sha256::digest(&bytes));
        let item=fixture_item(digest);
        let manifest=DatasetManifest { manifest_version:DATASET_MANIFEST_VERSION,dataset_id:"fixture-set".into(),
            description:"synthetic WAV ingestion test".into(),items:vec![
                item.clone(),
                DatasetItem { item_id:"validation".into(),audio_sha256:"b".repeat(64),split:DatasetSplit::Validation,..item.clone() },
                DatasetItem { item_id:"test".into(),audio_sha256:"c".repeat(64),split:DatasetSplit::Test,..item.clone() }
            ] };
        // Upload and status APIs require a previously validated, persisted manifest.
        save_manifest(&root,&manifest).await.unwrap();
        let declared=load_manifest_item(&root,"fixture-set","wav-fixture").await.unwrap();
        let receipt=ingest(Body::from(bytes.clone()),&root,"fixture-set",&declared).await.unwrap();
        assert_eq!(receipt.bytes,bytes.len() as u64);
        assert!(root.join(&receipt.object_key).exists());
        let receipt_path=root.join("records/fixture-set/wav-fixture.json");
        let stored: IngestReceipt=serde_json::from_slice(&fs::read(receipt_path).await.unwrap()).unwrap();
        assert_eq!(stored.audio_sha256,receipt.audio_sha256);
        assert_eq!(stored.object_key,receipt.object_key);
        let status=dataset_status(&root,"fixture-set").await.unwrap();
        assert_eq!(status.ingested_count,1);
        assert_eq!(status.missing_count,2);
        assert_eq!(status.items.iter().find(|x|x.item_id=="wav-fixture").unwrap().status,"ingested");
        let bad=DatasetItem { audio_sha256:"0".repeat(64), ..item.clone() };
        assert!(ingest(Body::from(bytes),&root,"fixture-set",&bad).await.is_err());
        let _=fs::remove_dir_all(root).await;
    }
    #[tokio::test] async fn object_integrity_check_detects_corruption() {
        let root = std::env::temp_dir().join(format!("fahrstuhlmusik-object-check-{}-{}",std::process::id(),TEMP_COUNTER.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir_all(&root).await.unwrap();
        let path = root.join("object.wav");
        fs::write(&path, b"verified audio bytes").await.unwrap();
        let digest = hex_digest(&Sha256::digest(b"verified audio bytes"));
        assert!(object_matches_digest(&path, &digest).await.unwrap());
        fs::write(&path, b"corrupted audio bytes").await.unwrap();
        assert!(!object_matches_digest(&path, &digest).await.unwrap());
        let _ = fs::remove_dir_all(root).await;
    }

    #[tokio::test] async fn persists_and_loads_manifest_items() {
        let root=std::env::temp_dir().join(format!("fahrstuhlmusik-manifest-{}-{}",std::process::id(),TEMP_COUNTER.fetch_add(1,Ordering::Relaxed)));
        let item=fixture_item("a".repeat(64));
        let manifest=DatasetManifest { manifest_version:DATASET_MANIFEST_VERSION,dataset_id:"fixture-set".into(),
            description:"fixture".into(),items:vec![
                item.clone(),
                DatasetItem { item_id:"validation".into(),audio_sha256:"b".repeat(64),split:DatasetSplit::Validation,..item.clone() },
                DatasetItem { item_id:"test".into(),audio_sha256:"c".repeat(64),split:DatasetSplit::Test,..item.clone() }
            ] };
        save_manifest(&root,&manifest).await.unwrap();
        let loaded=load_manifest_item(&root,"fixture-set","wav-fixture").await.unwrap();
        assert_eq!(loaded,item);
        assert!(load_manifest_item(&root,"fixture-set","unknown").await.is_err());
        let _=fs::remove_dir_all(root).await;
    }
}
