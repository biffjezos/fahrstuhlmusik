//! Reproducible scalar-audio quantizer baselines for codec evaluation.
//!
//! These deliberately simple baselines are not neural codecs. They provide
//! bitrate, distortion, and CPU-throughput reference points before selecting
//! a learned music codec for the target GPU and corpus.
use crate::{audio_preprocess, dataset_manifest::DatasetManifest};
use anyhow::{anyhow, Context, Result};
use hound::{SampleFormat, WavReader};
use serde::Serialize;
use std::{fs, io::BufReader, path::Path, time::Instant};

pub const EVALUATION_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize)]
pub struct QuantizerMetrics {
    pub candidate: &'static str,
    pub bits_per_sample: u8,
    pub encoded_bytes: u64,
    pub bitrate_bits_per_second: u64,
    pub signal_to_noise_db: Option<f64>,
    pub rms_error: f64,
    pub peak_absolute_error: u16,
    pub encode_decode_samples_per_second: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ItemEvaluation {
    pub item_id: String,
    pub split: String,
    pub source_sha256: String,
    pub canonical_audio_sha256: String,
    pub sample_rate: u32,
    pub sample_count: u64,
    pub duration_ms: u64,
    pub candidates: Vec<QuantizerMetrics>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CodecEvaluationReport {
    pub evaluation_version: u32,
    pub dataset_id: String,
    pub canonical_preprocessing_version: String,
    pub item_count: usize,
    pub note: &'static str,
    pub items: Vec<ItemEvaluation>,
}

#[derive(Default)]
struct Accumulator {
    signal_energy: f64,
    error_energy: f64,
    peak_error: u16,
    samples: u64,
}

impl Accumulator {
    fn push(&mut self, original: i16, reconstructed: i16) {
        let signal = f64::from(original);
        let error = i32::from(original) - i32::from(reconstructed);
        self.signal_energy += signal * signal;
        self.error_energy += f64::from(error * error);
        self.peak_error = self.peak_error.max(error.unsigned_abs().min(u16::MAX as u32) as u16);
        self.samples += 1;
    }

    fn metrics(&self, candidate: &'static str, sample_rate: u32, elapsed: std::time::Duration) -> QuantizerMetrics {
        let rms_error = if self.samples == 0 { 0.0 } else { (self.error_energy / self.samples as f64).sqrt() };
        let signal_to_noise_db = if self.error_energy == 0.0 {
            None
        } else if self.signal_energy == 0.0 {
            Some(0.0)
        } else {
            Some(10.0 * (self.signal_energy / self.error_energy).log10())
        };
        let elapsed_seconds = elapsed.as_secs_f64().max(1e-9);
        QuantizerMetrics {
            candidate,
            bits_per_sample: 8,
            encoded_bytes: self.samples,
            bitrate_bits_per_second: u64::from(sample_rate) * 8,
            signal_to_noise_db,
            rms_error,
            peak_absolute_error: self.peak_error,
            encode_decode_samples_per_second: (self.samples as f64 / elapsed_seconds) as u64,
        }
    }
}

fn linear_pcm8(sample: i16) -> i16 {
    let code = (i32::from(sample) + 32_768) / 257;
    (code * 257 - 32_768).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

fn mulaw8(sample: i16) -> i16 {
    let value = f64::from(sample) / 32_768.0;
    let magnitude = value.abs();
    let companded = value.signum() * (1.0 + 255.0 * magnitude).ln() / 256.0f64.ln();
    let code = ((companded + 1.0) * 127.5).round().clamp(0.0, 255.0);
    let decoded = code / 127.5 - 1.0;
    let expanded = decoded.signum() * ((256.0f64.powf(decoded.abs()) - 1.0) / 255.0);
    (expanded * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16
}

fn evaluate_candidate(
    path: &Path,
    item_id: &str,
    candidate: &'static str,
    quantize: fn(i16) -> i16,
) -> Result<(Accumulator, std::time::Duration)> {
    let file = fs::File::open(path)?;
    let mut reader = WavReader::new(BufReader::new(file))?;
    let spec = reader.spec();
    if spec.channels != 1 || spec.sample_rate != audio_preprocess::CANONICAL_SAMPLE_RATE
        || spec.bits_per_sample != 16 || spec.sample_format != SampleFormat::Int {
        return Err(anyhow!("Canonical audio for item '{item_id}' is not mono 22.05 kHz signed-16-bit PCM."));
    }
    let started = Instant::now();
    let mut accumulator = Accumulator::default();
    for sample in reader.samples::<i16>() {
        let original = sample.with_context(|| format!("Could not decode canonical WAV for item '{item_id}'"))?;
        accumulator.push(original, quantize(original));
    }
    let elapsed = started.elapsed();
    if accumulator.samples == 0 { return Err(anyhow!("Canonical WAV for item '{item_id}' contains no samples.")); }
    Ok((accumulator, elapsed))
}

fn evaluate_wav(path: &Path, item_id: &str, split: String, source_digest: String, canonical_digest: String) -> Result<ItemEvaluation> {
    let (linear, linear_elapsed) = evaluate_candidate(path, item_id, "linear-pcm8-baseline-v1", linear_pcm8)?;
    let (mulaw, mulaw_elapsed) = evaluate_candidate(path, item_id, "mu-law8-baseline-v1", mulaw8)?;
    let sample_count = linear.samples;
    if mulaw.samples != sample_count {
        return Err(anyhow!("Codec baseline passes produced inconsistent sample counts for item '{item_id}'."));
    }
    let sample_rate = audio_preprocess::CANONICAL_SAMPLE_RATE;
    let duration_ms = sample_count.saturating_mul(1000) / u64::from(sample_rate);
    Ok(ItemEvaluation {
        item_id: item_id.to_owned(),
        split,
        source_sha256: source_digest,
        canonical_audio_sha256: canonical_digest,
        sample_rate,
        sample_count,
        duration_ms,
        candidates: vec![
            linear.metrics("linear-pcm8-baseline-v1", sample_rate, linear_elapsed),
            mulaw.metrics("mu-law8-baseline-v1", sample_rate, mulaw_elapsed),
        ],
    })
}

/// Evaluate two deterministic 8-bit waveform baselines against verified canonical
/// audio. This is a measurement harness, not a neural codec selection.
pub fn evaluate_dataset(root: &Path, manifest: &DatasetManifest) -> Result<CodecEvaluationReport> {
    manifest.validate().map_err(|error| anyhow!("Invalid dataset manifest: {error}"))?;
    let mut items = Vec::with_capacity(manifest.items.len());
    for item in &manifest.items {
        let receipt = audio_preprocess::preprocess_object(root, &manifest.dataset_id, &item.item_id, &item.audio_sha256)
            .with_context(|| format!("Canonical preprocessing failed for item '{}'.", item.item_id))?;
        let path = root.join(&receipt.object_key);
        items.push(evaluate_wav(
            &path,
            &item.item_id,
            format!("{:?}", item.split).to_lowercase(),
            receipt.source_sha256,
            receipt.audio_sha256,
        )?);
    }
    Ok(CodecEvaluationReport {
        evaluation_version: EVALUATION_VERSION,
        dataset_id: manifest.dataset_id.clone(),
        canonical_preprocessing_version: audio_preprocess::PREPROCESSING_VERSION.to_owned(),
        item_count: items.len(),
        note: "Scalar quantizers are reference baselines only; they are not neural music codecs and do not justify selecting a production representation.",
        items,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantizer_baselines_are_bounded_and_distinct() {
        for sample in [i16::MIN, -16_000, -1, 0, 1, 16_000, i16::MAX] {
            let linear = linear_pcm8(sample);
            let mulaw = mulaw8(sample);
            assert!((i32::from(sample) - i32::from(linear)).unsigned_abs() <= 257);
            assert!((i32::from(mulaw)).abs() <= 32_768);
        }
        assert_ne!(linear_pcm8(1_000), mulaw8(1_000));
    }

    #[test]
    fn accumulator_reports_snr_and_rate() {
        let mut values = Accumulator::default();
        values.push(10_000, 9_900);
        let metrics = values.metrics("fixture", 22_050, std::time::Duration::from_secs(1));
        assert_eq!(metrics.encoded_bytes, 1);
        assert_eq!(metrics.bitrate_bits_per_second, 176_400);
        assert!(metrics.signal_to_noise_db.unwrap() > 0.0);
    }
}
