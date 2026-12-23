//! EnCodec 48 kHz stereo discrete-token runtime adapter.
//!
//! The worker is deliberately external to the Rust binary so each deployment
//! can install the PyTorch wheel matching its own CPU/CUDA environment.
use crate::{audio_decode::decode_to_float_wav, audio_preprocess, codec_training_data::TokenizedItemRef, dataset_manifest::DatasetManifest};
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

static WORKER_COUNTER: AtomicU64 = AtomicU64::new(0);

pub const CODEC_ID: &str = "facebook/encodec_48khz";
pub const CODEC_FORMAT_VERSION: u32 = 1;
pub const TARGET_BANDWIDTH_KBPS: f32 = 6.0;
pub const CODEC_SAMPLE_RATE: u32 = 48_000;
pub const CODEC_CHANNELS: u16 = 2;
pub const CODEBOOK_SIZE: u32 = 1_024;
pub const CODEBOOK_COUNT: u16 = 4;
pub const CODE_FRAME_RATE: u32 = 150;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct CodecSpec {
    pub codec_id: &'static str,
    pub format_version: u32,
    pub package: &'static str,
    pub sample_rate: u32,
    pub channels: u16,
    pub target_bandwidth_kbps: f32,
    pub codebook_size: u32,
    pub codebook_count: u16,
    pub frame_rate: u32,
    pub segment_seconds: f32,
    pub overlap_fraction: f32,
    pub normalization: &'static str,
}

impl Default for CodecSpec {
    fn default() -> Self {
        Self {
            codec_id: CODEC_ID,
            format_version: CODEC_FORMAT_VERSION,
            package: "encodec==0.1.1",
            sample_rate: CODEC_SAMPLE_RATE,
            channels: CODEC_CHANNELS,
            target_bandwidth_kbps: TARGET_BANDWIDTH_KBPS,
            codebook_size: CODEBOOK_SIZE,
            codebook_count: CODEBOOK_COUNT,
            frame_rate: CODE_FRAME_RATE,
            segment_seconds: 1.0,
            overlap_fraction: 0.01,
            normalization: "per-segment-rms-scale",
        }
    }
}

impl CodecSpec {
    pub fn validate(&self) -> Result<()> {
        if self.codec_id != CODEC_ID
            || self.format_version != CODEC_FORMAT_VERSION
            || self.package != "encodec==0.1.1"
            || self.sample_rate != CODEC_SAMPLE_RATE
            || self.channels != CODEC_CHANNELS
            || self.target_bandwidth_kbps != TARGET_BANDWIDTH_KBPS
            || self.codebook_size != CODEBOOK_SIZE
            || self.codebook_count != CODEBOOK_COUNT
            || self.frame_rate != CODE_FRAME_RATE
            || self.segment_seconds != 1.0
            || self.overlap_fraction != 0.01
            || self.normalization != "per-segment-rms-scale"
        {
            return Err(anyhow!("Unsupported EnCodec configuration; token artifacts require the pinned 48 kHz stereo 6 kbps format."));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RuntimeMetrics {
    pub device_type: String,
    pub device_name: String,
    pub model_load_seconds: f64,
    pub operation_seconds: f64,
    pub worker_total_seconds: f64,
    pub audio_duration_seconds: f64,
    pub realtime_factor: f64,
    pub audio_seconds_per_wall_second: f64,
    pub peak_process_rss_bytes: u64,
    pub peak_cuda_allocated_bytes: Option<u64>,
    pub peak_cuda_reserved_bytes: Option<u64>,
    pub gpu_utilization_percent: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct WorkerSummary {
    codec_id: String,
    bandwidth_kbps: f32,
    sample_rate: u32,
    channels: u16,
    codebook_count: u16,
    codebook_size: u32,
    frame_rate: u32,
    segment_count: usize,
    token_frame_count: u64,
    original_sample_count: u64,
    runtime: RuntimeMetrics,
    tokens_per_second: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenizedAudioReceipt {
    pub item_id: String,
    pub source_sha256: String,
    pub codec_input_sha256: String,
    pub preprocessing_version: String,
    pub codec: CodecSpec,
    pub segment_count: usize,
    pub token_frame_count: u64,
    pub audio_sample_count: u64,
    pub token_sha256: String,
    pub token_object_key: String,
    pub bytes: u64,
    pub tokens_per_second: f64,
    pub runtime: RuntimeMetrics,
}

fn worker_python() -> String {
    std::env::var("CODEC_PYTHON").unwrap_or_else(|_| "python3".to_owned())
}

fn worker_device() -> String {
    std::env::var("CODEC_DEVICE").unwrap_or_else(|_| "auto".to_owned())
}

fn worker_script() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("python/encodec_worker.py")
}

fn parse_worker_summary(stdout: &[u8]) -> Result<WorkerSummary> {
    let output = std::str::from_utf8(stdout).context("EnCodec worker output was not UTF-8")?;
    for line in output.lines().rev() {
        if let Ok(summary) = serde_json::from_str::<WorkerSummary>(line) {
            return Ok(summary);
        }
    }
    Err(anyhow!("EnCodec worker did not return a valid JSON summary. Output: {}", output.trim()))
}

fn validate_worker_summary(summary: &WorkerSummary, spec: &CodecSpec) -> Result<()> {
    if summary.codec_id != spec.codec_id
        || summary.bandwidth_kbps != spec.target_bandwidth_kbps
        || summary.sample_rate != spec.sample_rate
        || summary.channels != spec.channels
        || summary.codebook_count != spec.codebook_count
        || summary.codebook_size != spec.codebook_size
        || summary.frame_rate != spec.frame_rate
        || summary.segment_count == 0
        || summary.token_frame_count == 0
        || summary.original_sample_count == 0
        || !summary.tokens_per_second.is_finite()
        || summary.tokens_per_second <= 0.0
        || !summary.runtime.operation_seconds.is_finite()
        || summary.runtime.operation_seconds <= 0.0
        || !summary.runtime.audio_duration_seconds.is_finite()
        || summary.runtime.audio_duration_seconds <= 0.0
        || summary.runtime.peak_process_rss_bytes == 0
        || !summary.runtime.worker_total_seconds.is_finite()
        || summary.runtime.worker_total_seconds <= 0.0
        || !summary.runtime.realtime_factor.is_finite()
        || summary.runtime.realtime_factor <= 0.0
        || !summary.runtime.audio_seconds_per_wall_second.is_finite()
        || summary.runtime.audio_seconds_per_wall_second <= 0.0
        || !summary.runtime.model_load_seconds.is_finite()
        || summary.runtime.model_load_seconds < 0.0
        || summary.runtime.gpu_utilization_percent.is_some_and(|value| value > 100)
    {
        return Err(anyhow!("EnCodec worker returned metadata incompatible with the selected codec specification."));
    }
    Ok(())
}

fn tokenize_item(
    root: &Path,
    dataset_id: &str,
    item_id: &str,
    source_digest: &str,
    codec_input_digest: &str,
    codec_input_path: &Path,
    spec: &CodecSpec,
) -> Result<TokenizedAudioReceipt> {
    let staging = root.join("codec-staging");
    fs::create_dir_all(&staging)?;
    let nonce = WORKER_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = staging.join(format!("encodec-{}-{nonce}.fsc", std::process::id()));

    let output = Command::new(worker_python())
        .arg(worker_script())
        .arg("encode")
        .arg("--input")
        .arg(codec_input_path)
        .arg("--output")
        .arg(&temporary)
        .arg("--bandwidth-kbps")
        .arg(spec.target_bandwidth_kbps.to_string())
        .arg("--device")
        .arg(worker_device())
        .output()
        .context("Could not start EnCodec worker; install backend/python/requirements-codec.txt and configure PyTorch/torchaudio for this machine.")?;

    if !output.status.success() {
        let _ = fs::remove_file(&temporary);
        return Err(anyhow!(
            "EnCodec worker failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let summary = match parse_worker_summary(&output.stdout) {
        Ok(value) => value,
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
    };
    if let Err(error) = validate_worker_summary(&summary, spec) {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }

    let token_digest = match audio_preprocess::sha256_file(&temporary) {
        Ok(value) => value,
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
    };
    let object_key = format!(
        "codec-tokens/{}/encodec-48khz-6kbps-v{}/{}/{}.fsc",
        dataset_id,
        CODEC_FORMAT_VERSION,
        &token_digest[..2],
        token_digest
    );
    let destination = root.join(&object_key);
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    if destination.exists() {
        fs::remove_file(&temporary)?;
    } else if let Err(error) = fs::rename(&temporary, &destination) {
        let _ = fs::remove_file(&temporary);
        return Err(error.into());
    }
    let bytes = fs::metadata(&destination)?.len();

    Ok(TokenizedAudioReceipt {
        item_id: item_id.to_owned(),
        source_sha256: source_digest.to_owned(),
        codec_input_sha256: codec_input_digest.to_owned(),
        preprocessing_version: audio_preprocess::CODEC_INPUT_VERSION.to_owned(),
        codec: spec.clone(),
        segment_count: summary.segment_count,
        token_frame_count: summary.token_frame_count,
        audio_sample_count: summary.original_sample_count,
        token_sha256: token_digest,
        token_object_key: object_key,
        bytes,
        tokens_per_second: summary.tokens_per_second,
        runtime: summary.runtime,
    })
}

/// Ensure every manifest item has stored EnCodec tokens and return references
/// to them. Items tokenized earlier are reused, so tracks can be added to a
/// dataset after training has removed the older source audio.
/// `progress` gets the number of finished items and returns false to stop.
pub fn tokenize_dataset(
    root: &Path,
    manifest: &DatasetManifest,
    mut progress: impl FnMut(usize) -> bool,
) -> Result<Vec<TokenizedItemRef>> {
    manifest.validate().map_err(|error| anyhow!("Invalid dataset manifest: {error}"))?;
    let spec = CodecSpec::default();
    spec.validate()?;
    let receipts = root.join("codec-tokens").join(&manifest.dataset_id).join("receipts");
    fs::create_dir_all(&receipts)?;
    let mut items = Vec::with_capacity(manifest.items.len());

    for item in &manifest.items {
        if !progress(items.len()) { return Err(anyhow!("Cancelled.")); }
        let digest = item.audio_sha256.to_ascii_lowercase();
        let receipt_path = receipts.join(format!("{}.json", item.item_id));
        if let Some(stored) = stored_tokens(root, &receipt_path, &digest) {
            items.push(TokenizedItemRef { item_id: item.item_id.clone(), source_sha256: item.audio_sha256.clone(), ..stored });
            continue;
        }
        let source_path = root.join(format!("objects/{}/{}", &digest[..2], digest));
        if audio_preprocess::sha256_file(&source_path).ok().as_deref() != Some(digest.as_str()) {
            return Err(anyhow!("Audio for item '{}' is not on the server and it has no stored tokens. Upload the file again.", item.item_id));
        }
        let staging = root.join("codec-input-staging");
        fs::create_dir_all(&staging)?;
        let nonce = WORKER_COUNTER.fetch_add(1, Ordering::Relaxed);
        let codec_input_path = staging.join(format!("codec-input-{}-{nonce}.wav", std::process::id()));
        let decoded_path = staging.join(format!("decoded-{}-{nonce}.wav", std::process::id()));
        let result = (|| {
            let decoded = decode_to_float_wav(&source_path, &decoded_path)
                .with_context(|| format!("Codec input decoding failed for item '{}'.", item.item_id))?;
            if !matches!(decoded.channels, 1 | 2) {
                return Err(anyhow!("EnCodec v1 accepts mono or stereo source audio; item '{}' has {} channels. Convert multichannel audio to stereo explicitly before tokenization.", item.item_id, decoded.channels));
            }
            audio_preprocess::codec_input_wav(&decoded_path, &codec_input_path)
                .with_context(|| format!("Resampling failed for item '{}'.", item.item_id))?;
            let codec_input_digest = audio_preprocess::sha256_file(&codec_input_path)?;
            tokenize_item(
                root,
                &manifest.dataset_id,
                &item.item_id,
                &item.audio_sha256,
                &codec_input_digest,
                &codec_input_path,
                &spec,
            ).with_context(|| format!("EnCodec tokenization failed for item '{}'.", item.item_id))
        })();
        let _ = fs::remove_file(&decoded_path);
        let _ = fs::remove_file(&codec_input_path);
        let receipt = result?;
        fs::write(&receipt_path, serde_json::to_vec(&receipt)?)?;
        items.push(TokenizedItemRef {
            item_id: receipt.item_id,
            source_sha256: receipt.source_sha256,
            token_sha256: receipt.token_sha256,
            token_object_key: receipt.token_object_key,
        });
    }
    progress(items.len());
    Ok(items)
}

/// Tokens stored earlier for this exact source audio, if they are intact.
/// Tokens kept from an earlier run, if they were made from this source with the
/// current preprocessing and are still intact.
fn stored_tokens(root: &Path, receipt: &Path, source_digest: &str) -> Option<TokenizedItemRef> {
    #[derive(serde::Deserialize)]
    struct StoredReceipt {
        preprocessing_version: String,
        #[serde(flatten)]
        item: TokenizedItemRef,
    }
    let receipt: StoredReceipt = serde_json::from_slice(&fs::read(receipt).ok()?).ok()?;
    if receipt.preprocessing_version != audio_preprocess::CODEC_INPUT_VERSION {
        return None;
    }
    let stored = receipt.item;
    let intact = stored.source_sha256.eq_ignore_ascii_case(source_digest)
        && audio_preprocess::sha256_file(&root.join(&stored.token_object_key)).ok()? == stored.token_sha256;
    intact.then_some(stored)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_of_another_preprocessing_version_are_not_reused() {
        let root = std::env::temp_dir().join(format!("stored-tokens-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("tokens.fsc"), b"tokens").unwrap();
        let token_digest = audio_preprocess::sha256_file(&root.join("tokens.fsc")).unwrap();
        let receipt = root.join("item.json");
        let write = |version: Option<&str>| {
            let mut value = serde_json::json!({"item_id": "item", "source_sha256": "a",
                "token_sha256": token_digest, "token_object_key": "tokens.fsc"});
            if let Some(version) = version {
                value["preprocessing_version"] = version.into();
            }
            fs::write(&receipt, value.to_string()).unwrap();
        };
        write(Some(audio_preprocess::CODEC_INPUT_VERSION));
        assert!(stored_tokens(&root, &receipt, "a").is_some());
        for stale in [None, Some("older")] {
            write(stale);
            assert!(stored_tokens(&root, &receipt, "a").is_none());
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn selected_encodec_spec_is_versioned_and_consistent() {
        let spec = CodecSpec::default();
        assert!(spec.validate().is_ok());
        assert_eq!(spec.codebook_count, 4);
        assert_eq!(spec.codebook_size, 1_024);
        assert_eq!(spec.frame_rate, 150);
    }

    #[test]
    fn codec_spec_rejects_unversioned_or_modified_layouts() {
        let spec = CodecSpec {
            codebook_count: 8,
            ..CodecSpec::default()
        };
        assert!(spec.validate().is_err());
    }

    #[test]
    fn worker_summary_must_match_selected_codec() {
        let spec = CodecSpec::default();
        let summary = WorkerSummary {
            codec_id: CODEC_ID.to_owned(),
            bandwidth_kbps: 6.0,
            sample_rate: 48_000,
            channels: 2,
            codebook_count: 4,
            codebook_size: 1_024,
            frame_rate: 150,
            segment_count: 1,
            token_frame_count: 150,
            original_sample_count: 48_000,
            runtime: RuntimeMetrics {
                device_type: "cpu".to_owned(),
                device_name: "CPU".to_owned(),
                model_load_seconds: 0.1,
                operation_seconds: 1.0,
                worker_total_seconds: 1.2,
                audio_duration_seconds: 1.0,
                realtime_factor: 1.0,
                audio_seconds_per_wall_second: 0.8,
                peak_process_rss_bytes: 1024,
                peak_cuda_allocated_bytes: None,
                peak_cuda_reserved_bytes: None,
                gpu_utilization_percent: None,
            },
            tokens_per_second: 150.0,
        };
        assert!(validate_worker_summary(&summary, &spec).is_ok());
        let mut invalid = summary;
        invalid.codebook_count = 8;
        assert!(validate_worker_summary(&invalid, &spec).is_err());
    }
}
