//! Deterministic canonical WAV preprocessing. Source objects are never modified.
use anyhow::{anyhow, Result};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{collections::VecDeque, fs::File, io::BufReader, path::Path};

pub const CANONICAL_SAMPLE_RATE: u32 = 22_050;
pub const CANONICAL_CHANNELS: u16 = 1;
pub const PREPROCESSING_VERSION: &str = "mono-22050-sinc32-v1";
const LEFT_TAPS: i64 = 15;
const RIGHT_TAPS: i64 = 16;

#[derive(Debug, Serialize)]
pub struct CanonicalAudioReceipt {
    pub preprocessing_version: &'static str,
    pub source_sha256: String,
    pub audio_sha256: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
    pub duration_ms: u64,
    pub bytes: u64,
    pub object_key: String,
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) }
}

fn sample_at(ring: &VecDeque<f64>, base: u64, index: i64, first: f64, last: f64, read: u64) -> f64 {
    if index < 0 { return first; }
    if index as u64 >= read { return last; }
    let absolute = index as u64;
    if absolute < base { first } else { ring[(absolute - base) as usize] }
}

/// Stream-decode, arithmetic-mean downmix, and windowed-sinc resample to mono 22.05 kHz.
/// Uses a bounded sample window; output is deterministic for a given source and version.
pub fn canonicalize_wav(source: &Path, destination: &Path) -> Result<(u64, u64)> {
    let file = File::open(source)?;
    let mut reader = WavReader::new(BufReader::new(file))?;
    let spec = reader.spec();
    if spec.channels == 0 || spec.sample_rate == 0 {
        return Err(anyhow!("Invalid source WAV format."));
    }
    let scale = 2f64.powi((spec.bits_per_sample.saturating_sub(1)) as i32);
    let mut samples: Box<dyn Iterator<Item = std::result::Result<f64, hound::Error>> + '_> =
        match spec.sample_format {
            SampleFormat::Int if matches!(spec.bits_per_sample, 8 | 16 | 24 | 32) =>
                Box::new(reader.samples::<i32>().map(move |v| v.map(|x| x as f64 / scale))),
            SampleFormat::Float if spec.bits_per_sample == 32 =>
                Box::new(reader.samples::<f32>().map(|v| v.map(|x| x as f64))),
            _ => return Err(anyhow!("Unsupported WAV encoding for canonical preprocessing.")),
        };
    let output_spec = WavSpec { channels: 1, sample_rate: CANONICAL_SAMPLE_RATE, bits_per_sample: 16, sample_format: SampleFormat::Int };
    let mut writer = WavWriter::create(destination, output_spec)?;
    let ratio = spec.sample_rate as f64 / CANONICAL_SAMPLE_RATE as f64;
    let cutoff = 0.95 * (CANONICAL_SAMPLE_RATE as f64 / spec.sample_rate as f64).min(1.0);
    let mut ring = VecDeque::<f64>::new();
    let mut base = 0u64;
    let mut input_frames = 0u64;
    let mut channels = Vec::with_capacity(spec.channels as usize);
    let mut first = 0.0;
    let mut last = 0.0;
    let mut output_frames = 0u64;
    let mut next_position = 0.0f64;

    loop {
        while (input_frames as f64) <= next_position.floor() + RIGHT_TAPS as f64 && !channels.is_empty() || channels.is_empty() {
            channels.clear();
            for _ in 0..spec.channels {
                match samples.next() {
                    Some(Ok(value)) if value.is_finite() => channels.push(value),
                    Some(Ok(_)) => return Err(anyhow!("Source WAV contains a non-finite sample.")),
                    Some(Err(error)) => return Err(anyhow!("Invalid source WAV sample: {error}")),
                    None if channels.is_empty() => break,
                    None => return Err(anyhow!("Source WAV ends with an incomplete channel frame.")),
                }
            }
            if channels.is_empty() { break; }
            let mono = channels.iter().sum::<f64>() / spec.channels as f64;
            if input_frames == 0 { first = mono; }
            last = mono;
            ring.push_back(mono);
            input_frames += 1;
        }
        if input_frames == 0 { return Err(anyhow!("Source WAV contains no audio frames.")); }
        let target_frames = ((input_frames as u128 * CANONICAL_SAMPLE_RATE as u128 + spec.sample_rate as u128 / 2) / spec.sample_rate as u128) as u64;
        if output_frames >= target_frames { break; }
        let center = next_position.floor() as i64;
        if center + RIGHT_TAPS >= input_frames as i64 && samples.size_hint().0 == 0 && input_frames as f64 <= next_position.floor() + RIGHT_TAPS as f64 {
            // End-of-stream: the edge is extended with the final decoded sample.
        }
        let mut weighted = 0.0;
        let mut norm = 0.0;
        for tap in -LEFT_TAPS..=RIGHT_TAPS {
            let index = center + tap;
            let distance = next_position - index as f64;
            let window_position = (distance / (RIGHT_TAPS + 1) as f64).abs();
            if window_position >= 1.0 { continue; }
            let window = 0.5 + 0.5 * (std::f64::consts::PI * window_position).cos();
            let coefficient = cutoff * sinc(cutoff * distance) * window;
            let value = sample_at(&ring, base, index, first, last, input_frames);
            weighted += value * coefficient;
            norm += coefficient;
        }
        let value = if norm.abs() > 1e-12 { weighted / norm } else { 0.0 };
        writer.write_sample((value.clamp(-1.0, 1.0) * i16::MAX as f64).round() as i16)?;
        output_frames += 1;
        next_position = output_frames as f64 * ratio;
        let keep_from = (next_position.floor() as i64 - LEFT_TAPS).max(0) as u64;
        while base < keep_from && !ring.is_empty() { ring.pop_front(); base += 1; }
        if input_frames as f64 > next_position.floor() + RIGHT_TAPS as f64 { continue; }
        if samples.size_hint().0 == 0 { 
            // The iterator's lower bound is not a reliable EOF signal; the next loop probes it.
        }
    }
    writer.finalize()?;
    Ok((output_frames, std::fs::metadata(destination)?.len()))
}

pub fn sha256_file(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop { let count = file.read(&mut buffer)?; if count == 0 { break; } hash.update(&buffer[..count]); }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}
