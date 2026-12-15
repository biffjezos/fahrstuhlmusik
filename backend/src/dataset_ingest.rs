//! Streaming, bounded, content-addressed dataset audio ingestion.
use anyhow::{anyhow, Result};
use axum::body::Body;
use futures_util::StreamExt;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{path::{Path, PathBuf}, sync::atomic::{AtomicU64, Ordering}, time::{SystemTime, UNIX_EPOCH}};
use tokio::{fs, io::AsyncWriteExt};

pub const MAX_AUDIO_BYTES: u64 = 512 * 1024 * 1024;
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Serialize)]
pub struct IngestReceipt {
    pub dataset_id: String,
    pub item_id: String,
    pub audio_sha256: String,
    pub bytes: u64,
    pub object_key: String,
}

fn valid_id(value: &str) -> bool {
    !value.is_empty() && value.len() <= 128 && value != "." && value != ".."
        && value.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}
fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}
fn hex_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn temporary_path(parent: &Path) -> PathBuf {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".upload-{}-{nonce}-{counter}.tmp", std::process::id()))
}

/// Stream bytes to disk, verify the expected digest, then atomically publish.
pub async fn ingest(body: Body, root: &Path, dataset_id: &str, item_id: &str, expected_sha256: &str) -> Result<IngestReceipt> {
    if !valid_id(dataset_id) || !valid_id(item_id) {
        return Err(anyhow!("Dataset and item IDs must use 1..128 ASCII letters, digits, '-', '_' or '.', excluding '.' and '..'."));
    }
    if !valid_sha256(expected_sha256) {
        return Err(anyhow!("X-Content-SHA256 must contain exactly 64 hexadecimal characters."));
    }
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
    if !digest.eq_ignore_ascii_case(expected_sha256) {
        let _ = fs::remove_file(&temp).await;
        return Err(anyhow!("SHA-256 mismatch: received {digest}."));
    }
    let object_key = format!("objects/{}/{}", &digest[..2], digest);
    let object_path = root.join(&object_key);
    if let Some(parent) = object_path.parent() { fs::create_dir_all(parent).await?; }
    if fs::try_exists(&object_path).await? {
        fs::remove_file(&temp).await?;
    } else if let Err(error) = fs::rename(&temp, &object_path).await {
        let _ = fs::remove_file(&temp).await;
        return Err(error.into());
    }
    let receipt = IngestReceipt { dataset_id: dataset_id.into(), item_id: item_id.into(), audio_sha256: digest, bytes: total, object_key };
    let records = root.join("records").join(dataset_id);
    fs::create_dir_all(&records).await?;
    let record_temp = temporary_path(&records);
    fs::write(&record_temp, serde_json::to_vec_pretty(&receipt)?).await?;
    fs::rename(&record_temp, records.join(format!("{item_id}.json"))).await?;
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn rejects_path_like_ids() {
        assert!(!valid_id("../outside")); assert!(!valid_id("..")); assert!(!valid_id(""));
        assert!(valid_id("trip-hop_01.recording"));
    }
    #[test] fn validates_sha256_header() {
        assert!(valid_sha256(&"a".repeat(64))); assert!(!valid_sha256("abc"));
        assert!(!valid_sha256(&"g".repeat(64)));
    }
    #[tokio::test] async fn stores_matching_bytes_and_rejects_mismatch() {
        let root = std::env::temp_dir().join(format!("fahrstuhlmusik-ingest-{}-{}", std::process::id(), TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)));
        let bytes = b"small licensed audio fixture";
        let digest = hex_digest(&Sha256::digest(bytes));
        let receipt = ingest(Body::from(bytes.as_slice()), &root, "dataset-v1", "item-01", &digest).await.unwrap();
        assert_eq!(receipt.bytes, bytes.len() as u64);
        assert_eq!(fs::read(root.join(&receipt.object_key)).await.unwrap(), bytes);
        assert!(ingest(Body::from("different bytes"), &root, "dataset-v1", "item-02", &digest).await.is_err());
        let _ = fs::remove_dir_all(root).await;
    }
}
