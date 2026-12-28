//! The Transformer's training examples: a dataset's token files, cut into
//! chunks by `hmmly-codec-tokens` and labelled with their split.
use crate::digest;
use anyhow::{anyhow, Context, Result};
use fahrstuhlmusik_song::training::{special_tokens, PAD};
use hmmly_codec_tokens::{Chunk, Frame, SpecialTokens, TokenFile, CODEBOOKS};
use hmmly_dataset::conditioning;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub const SCHEMA_VERSION: u32 = 1;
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
    /// Number of codec frames in each model training example.
    pub chunk_frames: usize,
}


/// Cut a tokenized recording at the model's chunk length. Codec segments remain
/// untouched: a training chunk may span any number of them.
fn chunks_with_size(file: &TokenFile, tokens: SpecialTokens, chunk_frames: usize) -> Result<Vec<Chunk>> {
    if chunk_frames == 0 {
        return Err(anyhow!("chunk_frames must be at least one."));
    }
    let SpecialTokens { bos, eos, pad, vocabulary_size } = tokens;
    if [bos, eos, pad].iter().any(|&id| id < hmmly_codec_tokens::CODEBOOK_SIZE
        || u32::from(id) >= vocabulary_size)
        || bos == eos || bos == pad || eos == pad {
        return Err(anyhow!("Invalid special token IDs."));
    }
    if file.sample_count == 0 || file.segments.is_empty() {
        return Err(anyhow!("The token file contains no audio."));
    }
    let mut flat = Vec::new();
    let mut spans = Vec::with_capacity(file.segments.len());
    for segment in &file.segments {
        if segment.frames.is_empty() || !segment.scale.is_finite() || segment.scale <= 0.0 {
            return Err(anyhow!("Invalid codec segment."));
        }
        if segment.frames.iter().flatten().any(|&id| id >= hmmly_codec_tokens::CODEBOOK_SIZE) {
            return Err(anyhow!("A codec token is outside the codebook."));
        }
        spans.push((flat.len(), segment.frames.len(), segment.scale));
        flat.extend_from_slice(&segment.frames);
    }
    if flat.is_empty() {
        return Err(anyhow!("The token file contains no frames."));
    }
    let narrow = |n: usize| u32::try_from(n).map_err(|_| anyhow!("A codec segment is too large."));
    let mut out = Vec::with_capacity(flat.len().div_ceil(chunk_frames));
    let mut first = 0;
    for (index, frames) in flat.chunks(chunk_frames).enumerate() {
        let start = index.checked_mul(chunk_frames).ok_or_else(|| anyhow!("Chunk offset overflow."))?;
        let end = start + frames.len();
        while spans.get(first).is_some_and(|&(at, len, _)| at + len <= start) {
            first += 1;
        }
        let mut chunk = Chunk {
            index: index as u64,
            start_frame: start as u64,
            frame_count: frames.len(),
            input_ids: Vec::with_capacity(frames.len() + 1),
            labels: Vec::with_capacity(frames.len() + 1),
            loss_mask: vec![1; frames.len()],
            attention_mask: vec![1; frames.len() + 1],
            segment_boundaries: Vec::new(),
            segment_start_frames: Vec::new(),
            segment_frame_counts: Vec::new(),
            segment_scales: Vec::new(),
            is_final: end == flat.len(),
        };
        chunk.input_ids.push([bos; CODEBOOKS]);
        chunk.input_ids.extend_from_slice(frames);
        chunk.labels.extend_from_slice(frames);
        chunk.labels.push([eos; CODEBOOKS]);
        chunk.loss_mask.push(0);
        for &(at, len, scale) in spans[first..].iter().take_while(|span| span.0 < end) {
            chunk.segment_boundaries.push(narrow(at.saturating_sub(start))?);
            chunk.segment_start_frames.push(at as u64);
            chunk.segment_frame_counts.push(narrow(len)?);
            chunk.segment_scales.push(scale);
        }
        out.push(chunk);
    }
    Ok(out)
}

pub fn prepare(
    root: &Path,
    manifest: &hmmly_dataset::DatasetManifest,
    request: PrepareRequest,
) -> Result<PreparedCodecTrainingData> {
    manifest
        .validate()
        .map_err(|e| anyhow!("Invalid manifest: {e}"))?;
    if request.chunk_frames == 0 {
        return Err(anyhow!("chunk_frames must be at least one."));
    }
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
        let digest = digest::sha256_file(&token_path)?;
        if digest != reference.token_sha256 {
            return Err(anyhow!(
                "Token artifact digest mismatch for '{}'.",
                item.item_id
            ));
        }
        let file = File::open(&token_path)
            .with_context(|| format!("Cannot open token file {}", token_path.display()))?;
        let file = TokenFile::read(BufReader::new(file))?;
        let condition = conditioning(&item.metadata)?;
        for chunk in chunks_with_size(&file, special_tokens(), request.chunk_frames)? {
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
#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn model_chunk_sizes_preserve_frames_and_short_final_chunks() {
        let file = TokenFile {
            sample_count: 48_000,
            segments: vec![
                hmmly_codec_tokens::Segment { scale: 0.5, frames: vec![[1; 4]; 400] },
                hmmly_codec_tokens::Segment { scale: 0.75, frames: vec![[2; 4]; 300] },
            ],
        };
        for size in [1, 300, 512, 1_024, 2_048] {
            let chunks = chunks_with_size(&file, special_tokens(), size).unwrap();
            assert_eq!(chunks.iter().map(|c| c.frame_count).sum::<usize>(), 700);
            assert_eq!(chunks.first().unwrap().start_frame, 0);
            assert!(chunks.last().unwrap().is_final);
            assert_eq!(chunks.iter().filter(|c| c.is_final).count(), 1);
            assert!(chunks.iter().all(|c| c.input_ids.len() == c.frame_count + 1));
            assert!(chunks.iter().all(|c| c.labels.len() == c.frame_count + 1));
            assert!(chunks.iter().all(|c| c.loss_mask.last() == Some(&0)));
            if size > 700 {
                assert_eq!(chunks.len(), 1);
                assert_eq!(chunks[0].frame_count, 700);
            } else {
                assert!(chunks.last().unwrap().frame_count <= size);
            }
            assert!(chunks.iter().any(|c| c.segment_scales.contains(&0.75)));
        }
    }

    #[test]
    fn zero_training_chunk_size_is_rejected() {
        let file = TokenFile {
            sample_count: 1,
            segments: vec![hmmly_codec_tokens::Segment { scale: 1.0, frames: vec![[1; 4]] }],
        };
        assert!(chunks_with_size(&file, special_tokens(), 0).is_err());
    }

    #[test]
    fn special_tokens_are_outside_codec_vocabulary() {
        let tokens = special_tokens();
        for id in [tokens.bos, tokens.eos, tokens.pad] {
            assert!(id >= hmmly_codec_tokens::CODEBOOK_SIZE);
            assert!(u32::from(id) < tokens.vocabulary_size);
        }
    }
}
