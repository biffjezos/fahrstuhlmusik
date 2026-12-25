//! The Transformer's training examples: a dataset's token files, cut into
//! chunks by `hmmly-codec-tokens` and labelled with their split.
use anyhow::{anyhow, Context, Result};
use hmmly_codec_tokens::{chunks, Frame, SpecialTokens, TokenFile};
use hmmly_ml_audio::model::{BOS, EOS};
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
/// Fills a batch; chunks contain none.
const PAD: u16 = 1026;
/// The model's ids for what is not audio.
fn special_tokens() -> SpecialTokens {
    SpecialTokens {
        bos: BOS,
        eos: EOS,
        pad: PAD,
        vocabulary_size: u32::from(PAD) + 1,
    }
}
static WRITE_COUNTER: AtomicU64 = AtomicU64::new(0);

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
    /// [frame][codebook], including one BOS frame.
    pub input_ids: Vec<Frame>,
    /// Predict next-frame codebook IDs; terminal positions are masked.
    pub labels: Vec<Frame>,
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
        let file = File::open(&token_path)
            .with_context(|| format!("Cannot open token file {}", token_path.display()))?;
        let file = TokenFile::read(BufReader::new(file))?;
        let condition = conditioning(item)?;
        for chunk in chunks(&file, special_tokens())? {
            frame_total = frame_total.saturating_add(chunk.frame_count as u64);
            examples.push(TrainingExample {
                schema_version: SCHEMA_VERSION,
                architecture_id: hmmly_ml_audio::config::ARCHITECTURE_ID,
                codec_id: "facebook/encodec_48khz",
                codec_format_version: 1,
                pad_token_id: PAD,
                dataset_id: manifest.dataset_id.clone(),
                item_id: item.item_id.clone(),
                split: split.clone(),
                source_sha256: item.audio_sha256.clone(),
                token_sha256: reference.token_sha256.clone(),
                chunk_index: chunk.index,
                start_frame: chunk.start_frame,
                frame_count: chunk.frame_count,
                input_ids: chunk.input_ids,
                labels: chunk.labels,
                loss_mask: chunk.loss_mask,
                attention_mask: chunk.attention_mask,
                segment_boundaries: chunk.segment_boundaries,
                segment_start_frames: chunk.segment_start_frames,
                segment_frame_counts: chunk.segment_frame_counts,
                segment_scales: chunk.segment_scales,
                conditioning: condition.clone(),
                memory_update_before: chunk.index > 0,
                memory_update_after: !chunk.is_final,
                is_final_chunk: chunk.is_final,
            });
        }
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
        architecture_id: hmmly_ml_audio::config::ARCHITECTURE_ID,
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
        let tokens = special_tokens();
        for id in [tokens.bos, tokens.eos, tokens.pad] {
            assert!(id >= hmmly_codec_tokens::CODEBOOK_SIZE);
            assert!(u32::from(id) < tokens.vocabulary_size);
        }
    }
}
