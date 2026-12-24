//! EnCodec-specific, split-isolated Transformer training-example packing.
//!
//! FSCODEC1 stores segment-major codebook indices. This module validates the
//! container before producing frame-major, four-codebook 2-second examples.
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub const SCHEMA_VERSION: u32 = 1;
pub const FRAMES_PER_CHUNK: usize = 300;
pub const CODEBOOKS: usize = 4;
pub const CODEBOOK_SIZE: u16 = 1024;
pub const BOS_TOKEN: u16 = 1024;
pub const EOS_TOKEN: u16 = 1025;
pub const PAD_TOKEN: u16 = 1026;
pub const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;
static WRITE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Deserialize)]
struct ContainerHeader {
    format_version: u32,
    codec_id: String,
    codec_package: String,
    sample_rate: u32,
    channels: u16,
    bandwidth_kbps: f32,
    codebook_size: u32,
    codebook_count: u16,
    frame_rate: u32,
    segment_seconds: f32,
    overlap_fraction: f32,
    normalization: String,
    original_sample_count: u64,
    segments: Vec<Segment>,
    token_frame_count: u64,
}
#[derive(Debug, Deserialize)]
struct Segment {
    frame_count: usize,
    scale: f64,
}

#[derive(Debug, Clone, Serialize)]
#[cfg_attr(test, derive(Default))]
pub struct TrainingExample {
    pub schema_version: u32,
    pub architecture_id: &'static str,
    pub codec_id: &'static str,
    pub codec_format_version: u32,
    pub pad_token_id: u16,
    pub dataset_id: String,
    pub item_id: String,
    pub split: String,
    pub source_sha256: String,
    pub token_sha256: String,
    pub chunk_index: u64,
    pub start_frame: u64,
    pub frame_count: usize,
    /// [frame][codebook], including one BOS/EOS frame.
    pub input_ids: Vec<[u16; CODEBOOKS]>,
    /// Predict next-frame codebook IDs; terminal positions are masked.
    pub labels: Vec<[u16; CODEBOOKS]>,
    /// 1 for real next-frame targets; 0 for terminal/padding positions.
    pub loss_mask: Vec<u8>,
    pub attention_mask: Vec<u8>,
    pub segment_boundaries: Vec<u32>,
    pub segment_start_frames: Vec<u64>,
    pub segment_frame_counts: Vec<u32>,
    pub segment_scales: Vec<f64>,
    pub conditioning: BTreeMap<String, Value>,
    /// Memory is carried recurrently between chunks at runtime. These fields
    /// identify exact update boundaries; no fabricated latent memory targets.
    pub memory_update_before: bool,
    pub memory_update_after: bool,
    pub is_final_chunk: bool,
}
#[derive(Debug, Serialize)]
pub struct PreparedCodecTrainingData {
    pub schema_version: u32,
    pub architecture_id: &'static str,
    pub codec_id: &'static str,
    pub dataset_id: String,
    pub item_count: usize,
    pub example_count: usize,
    pub frame_count: u64,
    pub examples_path: String,
    pub examples: Vec<TrainingExample>,
}
#[derive(Debug, Deserialize)]
pub struct TokenizedItemRef {
    pub item_id: String,
    pub source_sha256: String,
    pub token_sha256: String,
    pub token_object_key: String,
}
#[derive(Debug)]
pub struct PrepareRequest {
    pub items: Vec<TokenizedItemRef>,
}

fn parse_container(path: &Path) -> Result<(ContainerHeader, Vec<Vec<[u16; CODEBOOKS]>>)> {
    let file = File::open(path)
        .with_context(|| format!("Cannot open token artifact {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic)?;
    if &magic != b"FSCODEC1" {
        return Err(anyhow!("Invalid FSCODEC1 magic."));
    }
    let mut len = [0u8; 4];
    reader.read_exact(&mut len)?;
    let header_len = u32::from_le_bytes(len) as usize;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(anyhow!("Invalid FSCODEC1 header length."));
    }
    let mut bytes = vec![0; header_len];
    reader.read_exact(&mut bytes)?;
    let header: ContainerHeader = serde_json::from_slice(&bytes)?;
    if header.format_version != 1
        || header.codec_id != "facebook/encodec_48khz"
        || header.codec_package != crate::codec_runtime::CODEC_PACKAGE
        || header.sample_rate != 48_000
        || header.channels != 2
        || header.bandwidth_kbps != 6.0
        || header.codebook_size != u32::from(CODEBOOK_SIZE)
        || header.codebook_count as usize != CODEBOOKS
        || header.frame_rate != 150
        || header.segment_seconds != 1.0
        || header.overlap_fraction != 0.01
        || header.normalization != "per-segment-rms-scale"
        || header.original_sample_count == 0
        || header.segments.is_empty()
    {
        return Err(anyhow!(
            "FSCODEC1 header does not match the supported EnCodec v1 contract."
        ));
    }
    let total: usize = header
        .segments
        .iter()
        .try_fold(0usize, |sum, s| {
            if s.frame_count == 0
                || s.frame_count > u32::MAX as usize
                || !s.scale.is_finite()
                || s.scale <= 0.0
            {
                return None;
            }
            sum.checked_add(s.frame_count)
        })
        .ok_or_else(|| anyhow!("Invalid or overflowing segment metadata."))?;
    if total as u64 != header.token_frame_count {
        return Err(anyhow!("FSCODEC1 frame count does not match its segments."));
    }
    let mut segments = Vec::with_capacity(header.segments.len());
    for segment in &header.segments {
        let count = segment
            .frame_count
            .checked_mul(CODEBOOKS)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow!("Token payload size overflow."))?;
        let mut payload = vec![0u8; count];
        reader.read_exact(&mut payload)?;
        let mut frames = Vec::with_capacity(segment.frame_count);
        // FSCODEC1 payloads are serialized as [codebook, frame] C-order arrays.
        for frame_index in 0..segment.frame_count {
            let mut frame = [0u16; CODEBOOKS];
            for (book, value) in frame.iter_mut().enumerate() {
                let cursor = (book * segment.frame_count + frame_index) * 2;
                let bytes = payload
                    .get(cursor..cursor + 2)
                    .and_then(|bytes| bytes.try_into().ok())
                    .ok_or_else(|| anyhow!("Token payload is truncated."))?;
                *value = u16::from_le_bytes(bytes);
                if *value >= CODEBOOK_SIZE {
                    return Err(anyhow!("Codebook index exceeds vocabulary."));
                }
            }
            frames.push(frame);
        }
        segments.push(frames);
    }
    let mut trailing = [0u8; 1];
    if reader.read(&mut trailing)? != 0 {
        return Err(anyhow!("Unexpected trailing bytes in FSCODEC1 artifact."));
    }
    Ok((header, segments))
}

/// The codebook ids of a token container, segment by segment.
#[cfg(test)]
pub(crate) fn read_tokens(path: &Path) -> Result<Vec<Vec<[u16; CODEBOOKS]>>> {
    Ok(parse_container(path)?.1)
}

fn conditioning(item: &crate::dataset_manifest::DatasetItem) -> Result<BTreeMap<String, Value>> {
    let mut values = BTreeMap::new();
    for key in [
        "genre",
        "mood",
        "key",
        "instrumentation",
        "tempo_bpm",
        "artist_name",
        "track_name",
        "release_year",
    ] {
        if let Some(raw) = item.metadata.get(key) {
            let value = raw.trim();
            if value.is_empty() {
                continue;
            }
            if key == "tempo_bpm" {
                let tempo: f64 = value.parse().context("Invalid tempo_bpm conditioning.")?;
                if !tempo.is_finite() || !(20.0..=300.0).contains(&tempo) {
                    return Err(anyhow!("tempo_bpm must be between 20 and 300."));
                }
                values.insert(key.to_owned(), serde_json::json!(tempo));
            } else {
                values.insert(
                    key.to_owned(),
                    serde_json::json!(value.chars().take(256).collect::<String>().to_lowercase()),
                );
            }
        }
    }
    Ok(values)
}

pub fn prepare(
    root: &Path,
    manifest: &crate::dataset_manifest::DatasetManifest,
    request: PrepareRequest,
) -> Result<PreparedCodecTrainingData> {
    manifest
        .validate()
        .map_err(|e| anyhow!("Invalid manifest: {e}"))?;
    if request.items.is_empty() {
        return Err(anyhow!("At least one tokenized item is required."));
    }
    let mut refs = BTreeMap::new();
    for reference in request.items {
        if refs.insert(reference.item_id.clone(), reference).is_some() {
            return Err(anyhow!("Duplicate item reference."));
        }
    }
    let mut examples = Vec::new();
    let mut frame_total = 0u64;
    let mut seen_splits = std::collections::BTreeSet::new();
    for item in &manifest.items {
        let Some(reference) = refs.remove(&item.item_id) else {
            continue;
        };
        let split = format!("{:?}", item.split).to_lowercase();
        seen_splits.insert(split.clone());
        if reference.source_sha256 != item.audio_sha256 {
            return Err(anyhow!(
                "Token receipt source digest does not match manifest item '{}'.",
                item.item_id
            ));
        }
        let relative = Path::new(&reference.token_object_key);
        if relative.is_absolute()
            || relative
                .components()
                .any(|c| !matches!(c, std::path::Component::Normal(_)))
        {
            return Err(anyhow!("Unsafe token object key."));
        }
        let token_path = root.join(relative);
        let digest = hex_digest(&token_path)?;
        if digest != reference.token_sha256 {
            return Err(anyhow!(
                "Token artifact digest mismatch for '{}'.",
                item.item_id
            ));
        }
        let (header, segments) = parse_container(&token_path)?;
        let mut flat = Vec::with_capacity(header.token_frame_count as usize);
        let mut boundaries = Vec::with_capacity(segments.len());
        let mut scales = Vec::with_capacity(segments.len());
        let mut offset = 0u32;
        for (segment, metadata) in segments.iter().zip(header.segments.iter()) {
            boundaries.push(offset);
            scales.push(metadata.scale);
            offset = offset
                .checked_add(segment.len() as u32)
                .ok_or_else(|| anyhow!("Frame offset overflow."))?;
            flat.extend_from_slice(segment);
        }
        let condition = conditioning(item)?;
        let total_frames = flat.len();
        for (chunk_index, chunk) in flat.chunks(FRAMES_PER_CHUNK).enumerate() {
            let start = chunk_index * FRAMES_PER_CHUNK;
            let final_chunk = start + chunk.len() == total_frames;
            let mut input_ids = Vec::with_capacity(chunk.len() + 1);
            let mut labels = Vec::with_capacity(chunk.len() + 1);
            // Next-frame prediction within the chunk only; the final frame's
            // next target is EOS, retained as an explicit supervised target.
            let mut loss_mask = vec![1u8; chunk.len()];
            loss_mask.push(0);
            let attention_mask = vec![1u8; chunk.len() + 1];
            input_ids.push([BOS_TOKEN; CODEBOOKS]);
            input_ids.extend_from_slice(chunk);
            labels.extend_from_slice(chunk);
            labels.push([EOS_TOKEN; CODEBOOKS]);
            let chunk_end = start + chunk.len();
            let overlapping: Vec<_> = segments
                .iter()
                .zip(&boundaries)
                .zip(&scales)
                .filter(|((segment, &first), _)| {
                    let first = first as usize;
                    first + segment.len() > start && first < chunk_end
                })
                .collect();
            let local_boundaries = overlapping
                .iter()
                .map(|((_, &first), _)| (first as usize).saturating_sub(start) as u32)
                .collect();
            let segment_start_frames = overlapping
                .iter()
                .map(|((_, &first), _)| u64::from(first))
                .collect();
            let segment_frame_counts = overlapping
                .iter()
                .map(|((segment, _), _)| segment.len() as u32)
                .collect();
            let local_scales = overlapping.iter().map(|(_, &scale)| scale).collect();
            examples.push(TrainingExample {
                schema_version: SCHEMA_VERSION,
                architecture_id: crate::generator_architecture::ARCHITECTURE_ID,
                codec_id: "facebook/encodec_48khz",
                codec_format_version: 1,
                pad_token_id: PAD_TOKEN,
                dataset_id: manifest.dataset_id.clone(),
                item_id: item.item_id.clone(),
                split: split.clone(),
                source_sha256: item.audio_sha256.clone(),
                token_sha256: reference.token_sha256.clone(),
                chunk_index: chunk_index as u64,
                start_frame: start as u64,
                frame_count: chunk.len(),
                input_ids,
                labels,
                loss_mask,
                attention_mask,
                segment_boundaries: local_boundaries,
                segment_start_frames,
                segment_frame_counts,
                segment_scales: local_scales,
                conditioning: condition.clone(),
                memory_update_before: chunk_index > 0,
                memory_update_after: !final_chunk,
                is_final_chunk: final_chunk,
            });
        }
        frame_total = frame_total.saturating_add(total_frames as u64);
    }
    if !refs.is_empty() {
        return Err(anyhow!(
            "Token references contain items not present in the dataset manifest."
        ));
    }
    let prepared_items = examples
        .iter()
        .map(|example| example.item_id.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    if prepared_items != manifest.items.len() {
        return Err(anyhow!("Token receipts must cover every manifest item before preparing the Transformer training dataset."));
    }
    if seen_splits.is_empty() {
        return Err(anyhow!("No tokenized manifest items were supplied."));
    }
    // Output is partitioned by split: no sequence can cross train/validation/test.
    let directory = root.join("training-examples").join(&manifest.dataset_id);
    fs::create_dir_all(&directory)?;
    let relative_path = format!(
        "training-examples/{}/encodec-frame-examples-v{}.jsonl",
        manifest.dataset_id, SCHEMA_VERSION
    );
    let destination: PathBuf = root.join(&relative_path);
    let temp = directory.join(format!(
        ".examples-{}-{}.tmp",
        std::process::id(),
        WRITE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let file = File::options().write(true).create_new(true).open(&temp)?;
    let mut writer = BufWriter::new(file);
    for split in ["train", "validation", "test"] {
        for example in examples.iter().filter(|e| e.split == split) {
            serde_json::to_writer(&mut writer, example)?;
            writer.write_all(b"\n")?;
        }
    }
    writer.flush()?;
    writer.get_ref().sync_all()?;
    drop(writer);
    if let Err(error) = fs::rename(&temp, &destination) {
        let _ = fs::remove_file(&temp);
        return Err(error.into());
    }
    Ok(PreparedCodecTrainingData {
        schema_version: SCHEMA_VERSION,
        architecture_id: crate::generator_architecture::ARCHITECTURE_ID,
        codec_id: "facebook/encodec_48khz",
        dataset_id: manifest.dataset_id.clone(),
        item_count: examples
            .iter()
            .map(|e| e.item_id.as_str())
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        example_count: examples.len(),
        frame_count: frame_total,
        examples_path: relative_path,
        examples,
    })
}
fn hex_digest(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(buffer.get(..n).unwrap_or_default());
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn special_tokens_are_outside_codec_vocabulary() {
        assert_eq!(BOS_TOKEN, 1024);
        assert_eq!(EOS_TOKEN, 1025);
        assert_eq!(PAD_TOKEN, 1026);
    }

    #[test]
    fn parses_fscodec_codebook_major_payload_into_frame_major_tokens() {
        let path = std::env::temp_dir().join(format!("fscodec-order-{}.fsc", std::process::id()));
        let header = serde_json::json!({
            "format_version":1,"codec_id":"facebook/encodec_48khz","codec_package":"hmmly-ml",
            "sample_rate":48000,"channels":2,"bandwidth_kbps":6.0,"codebook_size":1024,
            "codebook_count":4,"frame_rate":150,"segment_seconds":1.0,"overlap_fraction":0.01,
            "normalization":"per-segment-rms-scale","original_sample_count":640,
            "segments":[{"frame_count":2,"scale":1.0}],"token_frame_count":2
        });
        let encoded = serde_json::to_vec(&header).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"FSCODEC1");
        bytes.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&encoded);
        // Codebook-major values: book0=[0,1], book1=[10,11], ...
        for book in 0..4u16 {
            for frame in 0..2u16 {
                bytes.extend_from_slice(&(book * 10 + frame).to_le_bytes());
            }
        }
        fs::write(&path, bytes).unwrap();
        let (_, segments) = parse_container(&path).unwrap();
        assert_eq!(segments[0], vec![[0, 10, 20, 30], [1, 11, 21, 31]]);
        let _ = fs::remove_file(path);
    }
}
