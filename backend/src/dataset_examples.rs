//! Versioned, codec-neutral sequence-example preparation for canonical audio.
//!
//! These examples describe sample-frame windows and normalized conditioning metadata.
//! They are not codec tokens and must not be passed to a neural tokenizer/model.
use crate::{audio_preprocess, dataset_manifest::{DatasetManifest, DatasetItem}};
use anyhow::{anyhow, Context, Result};
use serde::Serialize;
use std::{fs, io::Write, path::{Path, PathBuf}, sync::atomic::{AtomicU64, Ordering}};

static EXAMPLE_WRITE_COUNTER: AtomicU64 = AtomicU64::new(0);

pub const EXAMPLE_SCHEMA_VERSION: u32 = 1;
pub const WINDOW_SECONDS: u64 = 10;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ConditioningMetadata {
    pub genre: Option<String>,
    pub mood: Option<String>,
    pub key: Option<String>,
    pub instrumentation: Option<String>,
    pub tempo_bpm: Option<f64>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SequenceWindow {
    pub window_index: u64,
    pub start_frame: u64,
    pub frame_count: u64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SequenceExample {
    pub schema_version: u32,
    pub dataset_id: String,
    pub item_id: String,
    pub split: String,
    pub source_sha256: String,
    pub canonical_audio_sha256: String,
    pub preprocessing_version: String,
    pub audio_object_key: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub total_frames: u64,
    pub conditioning: ConditioningMetadata,
    pub windows: Vec<SequenceWindow>,
}

#[derive(Debug, Serialize)]
pub struct PreparedExamples {
    pub schema_version: u32,
    pub dataset_id: String,
    pub item_count: usize,
    pub window_count: usize,
    pub window_seconds: u64,
    pub sample_rate: u32,
    pub examples_path: String,
    pub examples: Vec<SequenceExample>,
}

fn normalized_text(item: &DatasetItem, key: &str) -> Option<String> {
    item.metadata.get(key).map(|value| value.trim().to_lowercase())
        .filter(|value| !value.is_empty())
        .map(|value| value.chars().take(256).collect())
}

fn conditioning(item: &DatasetItem) -> Result<ConditioningMetadata> {
    let tempo_bpm = match item.metadata.get("tempo_bpm") {
        Some(value) => {
            let tempo = value.trim().parse::<f64>()
                .map_err(|_| anyhow!("Item '{}' has invalid tempo_bpm metadata.", item.item_id))?;
            if !tempo.is_finite() || !(20.0..=300.0).contains(&tempo) {
                return Err(anyhow!("Item '{}' tempo_bpm must be between 20 and 300.", item.item_id));
            }
            Some(tempo)
        }
        None => None,
    };
    Ok(ConditioningMetadata {
        genre: normalized_text(item, "genre"),
        mood: normalized_text(item, "mood"),
        key: normalized_text(item, "key"),
        instrumentation: normalized_text(item, "instrumentation"),
        tempo_bpm,
    })
}

fn split_name(item: &DatasetItem) -> String {
    format!("{:?}", item.split).to_lowercase()
}

/// Create canonical-audio-backed, fixed-duration sample-frame windows for every
/// manifest item and persist the versioned JSONL index atomically.
pub fn prepare_examples(root: &Path, manifest: &DatasetManifest) -> Result<PreparedExamples> {
    manifest.validate().map_err(|error| anyhow!("Invalid dataset manifest: {error}"))?;
    let mut examples = Vec::with_capacity(manifest.items.len());
    let window_frames = audio_preprocess::CANONICAL_SAMPLE_RATE as u64 * WINDOW_SECONDS;
    let dataset_id = manifest.dataset_id.clone();

    for item in &manifest.items {
        let condition = conditioning(item)?;
        let receipt = audio_preprocess::preprocess_object(
            root, &dataset_id, &item.item_id, &item.audio_sha256,
        ).with_context(|| format!("Canonical preprocessing failed for item '{}'; verify it has been ingested.", item.item_id))?;
        let mut windows = Vec::new();
        let mut start = 0u64;
        let mut index = 0u64;
        while start < receipt.frames {
            let count = window_frames.min(receipt.frames - start);
            windows.push(SequenceWindow { window_index: index, start_frame: start, frame_count: count });
            start = start.saturating_add(count);
            index += 1;
        }
        examples.push(SequenceExample {
            schema_version: EXAMPLE_SCHEMA_VERSION,
            dataset_id: dataset_id.clone(),
            item_id: item.item_id.clone(),
            split: split_name(item),
            source_sha256: receipt.source_sha256,
            canonical_audio_sha256: receipt.audio_sha256,
            preprocessing_version: receipt.preprocessing_version.to_string(),
            audio_object_key: receipt.object_key,
            sample_rate: receipt.sample_rate,
            channels: receipt.channels,
            total_frames: receipt.frames,
            conditioning: condition,
            windows,
        });
    }

    let window_count = examples.iter().map(|example| example.windows.len()).sum();
    let directory = root.join("examples").join(&dataset_id);
    fs::create_dir_all(&directory)?;
    let relative_path = format!("examples/{dataset_id}/sequence-examples-v{EXAMPLE_SCHEMA_VERSION}.jsonl");
    let destination: PathBuf = root.join(&relative_path);
    let counter = EXAMPLE_WRITE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = directory.join(format!(".sequence-examples-{}-{}-{}.tmp", std::process::id(), window_count, counter));
    let file = fs::OpenOptions::new().write(true).create_new(true).open(&temporary)?;
    let mut writer = std::io::BufWriter::new(file);
    for example in &examples {
        serde_json::to_writer(&mut writer, example)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    writer.get_ref().sync_all()?;
    drop(writer);
    if let Err(error) = fs::rename(&temporary, &destination) {
        let _ = fs::remove_file(&temporary);
        return Err(error.into());
    }

    Ok(PreparedExamples {
        schema_version: EXAMPLE_SCHEMA_VERSION,
        dataset_id,
        item_count: examples.len(),
        window_count,
        window_seconds: WINDOW_SECONDS,
        sample_rate: audio_preprocess::CANONICAL_SAMPLE_RATE,
        examples_path: relative_path,
        examples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset_manifest::{DatasetItem, DatasetSplit, DATASET_MANIFEST_VERSION};
    use sha2::{Digest, Sha256};
    use hound::{SampleFormat, WavSpec, WavWriter};
    use std::collections::HashMap;

    fn item(id: &str, digest: String, split: DatasetSplit) -> DatasetItem {
        let mut metadata = HashMap::new();
        metadata.insert("genre".into(), "  Trip-Hop ".into());
        metadata.insert("mood".into(), "Nocturnal".into());
        metadata.insert("tempo_bpm".into(), "92".into());
        DatasetItem { item_id:id.into(), audio_sha256:digest, duration_ms:1_000,
            sample_rate:22_050, channels:1, split, provenance:"synthetic fixture".into(),
            rights_basis:"synthetic fixture".into(), metadata }
    }

    #[test]
    fn prepares_canonical_windows_and_normalized_conditioning() {
        let root = std::env::temp_dir().join(format!("sequence-examples-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let mut items = Vec::new();
        for (index, split) in [DatasetSplit::Train, DatasetSplit::Validation, DatasetSplit::Test].into_iter().enumerate() {
            let source = root.join(format!("source-{index}.wav"));
            let mut wav = WavWriter::create(&source, WavSpec { channels:1, sample_rate:22_050,
                bits_per_sample:16, sample_format:SampleFormat::Int }).unwrap();
            for n in 0..22_050 { wav.write_sample(((n + index as i32) % 100) as i16).unwrap(); }
            wav.finalize().unwrap();
            let bytes = fs::read(&source).unwrap();
            let digest = Sha256::digest(&bytes).iter().map(|byte| format!("{byte:02x}")).collect::<String>();
            let object_key = format!("objects/{}/{}", &digest[..2], digest);
            fs::create_dir_all(root.join("objects").join(&digest[..2])).unwrap();
            fs::copy(&source, root.join(object_key)).unwrap();
            items.push(item(&format!("item-{index}"), digest, split));
        }
        let manifest = DatasetManifest { manifest_version:DATASET_MANIFEST_VERSION,
            dataset_id:"fixture-set".into(), description:"fixture".into(), items };
        let prepared = prepare_examples(&root, &manifest).unwrap();
        assert_eq!(prepared.item_count, 3);
        assert_eq!(prepared.window_count, 3);
        assert_eq!(prepared.examples[0].windows[0].frame_count, 22_050);
        assert_eq!(prepared.examples[0].conditioning.genre.as_deref(), Some("trip-hop"));
        assert_eq!(prepared.examples[0].conditioning.tempo_bpm, Some(92.0));
        assert!(root.join(prepared.examples_path).exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_invalid_tempo_conditioning() {
        let bad = {
            let mut value = item("bad", "a".repeat(64), DatasetSplit::Train);
            value.metadata.insert("tempo_bpm".into(), "999".into());
            value
        };
        assert!(conditioning(&bad).is_err());
    }
}
