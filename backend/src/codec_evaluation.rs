//! Reproducible scalar-audio quantizer baselines for codec evaluation.
//!
//! These deliberately simple baselines are not neural codecs. They provide
//! bitrate, distortion, and CPU-throughput reference points before selecting
//! a learned music codec for the target GPU and corpus.
use crate::{
    audio_preprocess,
    dataset_manifest::DatasetManifest,
    sequence_packing::{SequencePacker, DEFAULT_MAX_SEQUENCE_TOKENS},
};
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
    pub packed_sequence_count: u64,
    pub packed_token_count: u64,
    pub max_sequence_tokens: usize,
    pub final_sequence_tokens: usize,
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
pub struct CodecSelectionGate {
    pub status: &'static str,
    pub production_codec_selected: bool,
    pub blockers: Vec<&'static str>,
    pub required_evidence: Vec<&'static str>,
}

fn codec_selection_gate() -> CodecSelectionGate {
    CodecSelectionGate {
        status: "initial_codec_selected_and_tokenizer_integrated",
        production_codec_selected: true,
        blockers: vec![
            "The existing canonical audio path is mono; the initial stereo codec adapter currently duplicates that mono signal. Stereo-preserving source preprocessing remains required before full-stereo training.",
        ],
        required_evidence: vec![
            "Add a stereo-preserving codec preprocessing path and retain original channel information.",
            "Review applicable model-weight usage terms before redistribution or restricted deployment.",
        ],
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CodecEvaluationReport {
    pub evaluation_version: u32,
    pub dataset_id: String,
    pub canonical_preprocessing_version: String,
    pub item_count: usize,
    pub note: &'static str,
    pub benchmark_scope: &'static str,
    pub selection_gate: CodecSelectionGate,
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
        self.peak_error = self
            .peak_error
            .max(error.unsigned_abs().min(u16::MAX as u32) as u16);
        self.samples += 1;
    }

    fn metrics(
        &self,
        candidate: &'static str,
        sample_rate: u32,
        elapsed: std::time::Duration,
        packing: crate::sequence_packing::PackingSummary,
    ) -> QuantizerMetrics {
        let rms_error = if self.samples == 0 {
            0.0
        } else {
            (self.error_energy / self.samples as f64).sqrt()
        };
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
            packed_sequence_count: packing.sequence_count,
            packed_token_count: packing.token_count,
            max_sequence_tokens: packing.max_sequence_tokens,
            final_sequence_tokens: packing.final_sequence_tokens,
        }
    }
}

fn linear_pcm8_code(sample: i16) -> u32 {
    ((i32::from(sample) + 32_768) / 257) as u32
}

fn linear_pcm8(sample: i16) -> i16 {
    let code = linear_pcm8_code(sample) as i32;
    (code * 257 - 32_768).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

fn mulaw8_code(sample: i16) -> u32 {
    let value = f64::from(sample) / 32_768.0;
    let magnitude = value.abs();
    let companded = value.signum() * (1.0 + 255.0 * magnitude).ln() / 256.0f64.ln();
    ((companded + 1.0) * 127.5).round().clamp(0.0, 255.0) as u32
}

fn mulaw8(sample: i16) -> i16 {
    let code = f64::from(mulaw8_code(sample));
    let decoded = code / 127.5 - 1.0;
    let expanded = decoded.signum() * ((256.0f64.powf(decoded.abs()) - 1.0) / 255.0);
    (expanded * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16
}

fn evaluate_candidate(
    path: &Path,
    item_id: &str,
    quantize: fn(i16) -> (u32, i16),
) -> Result<(
    Accumulator,
    std::time::Duration,
    crate::sequence_packing::PackingSummary,
)> {
    let file = fs::File::open(path)?;
    let mut reader = WavReader::new(BufReader::new(file))?;
    let spec = reader.spec();
    if spec.channels != 1
        || spec.sample_rate != audio_preprocess::CANONICAL_SAMPLE_RATE
        || spec.bits_per_sample != 16
        || spec.sample_format != SampleFormat::Int
    {
        return Err(anyhow!(
            "Canonical audio for item '{item_id}' is not mono 22.05 kHz signed-16-bit PCM."
        ));
    }
    let started = Instant::now();
    let mut accumulator = Accumulator::default();
    let mut packer = SequencePacker::new(DEFAULT_MAX_SEQUENCE_TOKENS)?;
    for sample in reader.samples::<i16>() {
        let original = sample
            .with_context(|| format!("Could not decode canonical WAV for item '{item_id}'"))?;
        let (token, reconstructed) = quantize(original);
        accumulator.push(original, reconstructed);
        if let Some(completed_sequence) = packer.push(token) {
            packer.recycle(completed_sequence);
        }
    }
    let elapsed = started.elapsed();
    if accumulator.samples == 0 {
        return Err(anyhow!(
            "Canonical WAV for item '{item_id}' contains no samples."
        ));
    }
    let _final_sequence = packer.finish();
    Ok((accumulator, elapsed, packer.summary()))
}

fn evaluate_wav(
    path: &Path,
    item_id: &str,
    split: String,
    source_digest: String,
    canonical_digest: String,
) -> Result<ItemEvaluation> {
    let (linear, linear_elapsed, linear_packing) = evaluate_candidate(path, item_id, |sample| {
        (linear_pcm8_code(sample), linear_pcm8(sample))
    })?;
    let (mulaw, mulaw_elapsed, mulaw_packing) = evaluate_candidate(path, item_id, |sample| {
        (mulaw8_code(sample), mulaw8(sample))
    })?;
    let sample_count = linear.samples;
    if mulaw.samples != sample_count {
        return Err(anyhow!(
            "Codec baseline passes produced inconsistent sample counts for item '{item_id}'."
        ));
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
            linear.metrics(
                "linear-pcm8-baseline-v1",
                sample_rate,
                linear_elapsed,
                linear_packing,
            ),
            mulaw.metrics(
                "mu-law8-baseline-v1",
                sample_rate,
                mulaw_elapsed,
                mulaw_packing,
            ),
        ],
    })
}

/// Evaluate two deterministic 8-bit waveform baselines against verified canonical
/// audio. This is a measurement harness, not a neural codec selection.
pub fn evaluate_dataset(root: &Path, manifest: &DatasetManifest) -> Result<CodecEvaluationReport> {
    manifest
        .validate()
        .map_err(|error| anyhow!("Invalid dataset manifest: {error}"))?;
    let mut items = Vec::with_capacity(manifest.items.len());
    for item in &manifest.items {
        let evaluation = audio_preprocess::with_canonical_audio(
            root,
            &item.audio_sha256,
            |path, canonical_digest| {
                evaluate_wav(
                    path,
                    &item.item_id,
                    format!("{:?}", item.split).to_lowercase(),
                    item.audio_sha256.to_ascii_lowercase(),
                    canonical_digest.to_owned(),
                )
            },
        )
        .with_context(|| format!("Codec evaluation failed for item '{}'.", item.item_id))?;
        items.push(evaluation);
    }
    Ok(CodecEvaluationReport {
        evaluation_version: EVALUATION_VERSION,
        dataset_id: manifest.dataset_id.clone(),
        canonical_preprocessing_version: audio_preprocess::PREPROCESSING_VERSION.to_owned(),
        item_count: items.len(),
        note: "Scalar quantizers and their 4,096-token packing counts are optional reference diagnostics only; EnCodec is the selected learned representation, and these baselines are not training-ready sequences.",
        benchmark_scope: "Optional CPU-only scalar quantizer diagnostics; no hardware performance claim is made.",
        selection_gate: codec_selection_gate(),
        items,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_codec_selection_is_recorded_without_hardware_benchmarks() {
        let gate = codec_selection_gate();
        assert!(gate.production_codec_selected);
        assert_eq!(
            gate.status,
            "initial_codec_selected_and_tokenizer_integrated"
        );
        assert_eq!(gate.blockers.len(), 1);
        assert!(gate
            .required_evidence
            .iter()
            .any(|entry| entry.contains("stereo-preserving")));
    }

    #[test]
    fn quantizer_baselines_are_bounded_and_distinct() {
        for sample in [i16::MIN, -16_000, -1, 0, 1, 16_000, i16::MAX] {
            let linear = linear_pcm8(sample);
            let mulaw = mulaw8(sample);
            assert!((i32::from(sample) - i32::from(linear)).unsigned_abs() <= 257);
            assert!((i32::from(mulaw)).abs() <= 32_768);
            assert!(linear_pcm8_code(sample) <= 255);
            assert!(mulaw8_code(sample) <= 255);
        }
        assert_ne!(linear_pcm8(1_000), mulaw8(1_000));
    }

    #[test]
    fn accumulator_reports_snr_and_rate() {
        let mut values = Accumulator::default();
        values.push(10_000, 9_900);
        let metrics = values.metrics(
            "fixture",
            22_050,
            std::time::Duration::from_secs(1),
            crate::sequence_packing::PackingSummary {
                sequence_count: 1,
                token_count: 1,
                max_sequence_tokens: DEFAULT_MAX_SEQUENCE_TOKENS,
                final_sequence_tokens: 1,
            },
        );
        assert_eq!(metrics.encoded_bytes, 1);
        assert_eq!(metrics.bitrate_bits_per_second, 176_400);
        assert!(metrics.signal_to_noise_db.unwrap() > 0.0);
        assert_eq!(metrics.packed_sequence_count, 1);
        assert_eq!(metrics.packed_token_count, 1);
        assert_eq!(metrics.final_sequence_tokens, 1);
    }
}
