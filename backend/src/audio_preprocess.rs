//! Deterministic canonical WAV preprocessing. Source objects are never modified.
use crate::audio_decode::decode_to_float_wav;
use anyhow::{anyhow, Result};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use sha2::{Digest, Sha256};
use std::{collections::VecDeque, fs::File, io::{BufReader, Read}, path::{Path, PathBuf}, sync::atomic::{AtomicU64, Ordering}};

static PREPROCESS_COUNTER: AtomicU64 = AtomicU64::new(0);

pub const CANONICAL_SAMPLE_RATE: u32 = 22_050;
pub const CANONICAL_CHANNELS: u16 = 1;
pub const PREPROCESSING_VERSION: &str = "mono-22050-sinc32-v2";
const LEFT_TAPS: i64 = 15;
const RIGHT_TAPS: i64 = 16;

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
    let mut probe = File::open(source)?;
    let mut magic = [0u8; 8];
    let magic_len = probe.read(&mut magic)?;
    drop(probe);
    if magic_len == 8 && &magic == b"FMSKPCM1" {
        let nonce = PREPROCESS_COUNTER.fetch_add(1, Ordering::Relaxed);
        let decoded_path = destination.with_extension(format!("decoded-{}-{nonce}.wav", std::process::id()));
        let result = (|| {
            decode_to_float_wav(source, &decoded_path)?;
            canonicalize_wav(&decoded_path, destination)
        })();
        let _ = std::fs::remove_file(&decoded_path);
        return result;
    }
    let file = File::open(source)?;
    let mut reader = WavReader::new(BufReader::new(file))?;
    let spec = reader.spec();
    if spec.channels == 0 || spec.sample_rate == 0 {
        return Err(anyhow!("Invalid source WAV format."));
    }
    let source_frames = reader.duration() as u64;
    if source_frames == 0 { return Err(anyhow!("Source WAV contains no audio frames.")); }
    let target_frames = ((source_frames as u128 * CANONICAL_SAMPLE_RATE as u128 + spec.sample_rate as u128 / 2) / spec.sample_rate as u128) as u64;
    let scale = 2f64.powi((spec.bits_per_sample.saturating_sub(1)) as i32);
    let mut samples: Box<dyn Iterator<Item = std::result::Result<f64, hound::Error>> + '_> =
        match spec.sample_format {
            SampleFormat::Int if matches!(spec.bits_per_sample, 8 | 16 | 24 | 32) =>
                Box::new(reader.samples::<i32>().map(move |v| v.map(|x| x as f64 / scale))),
            SampleFormat::Float if spec.bits_per_sample == 32 =>
                Box::new(reader.samples::<f32>().map(|v| v.map(|x| x as f64))),
            _ => return Err(anyhow!("Unsupported WAV encoding for canonical preprocessing.")),
        };
    let output_spec = WavSpec { channels: CANONICAL_CHANNELS, sample_rate: CANONICAL_SAMPLE_RATE, bits_per_sample: 16, sample_format: SampleFormat::Int };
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
        while input_frames < source_frames && (input_frames as f64) <= next_position.floor() + RIGHT_TAPS as f64 {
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
        if output_frames >= target_frames { break; }
        let center = next_position.floor() as i64;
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
    }
    if input_frames != source_frames { return Err(anyhow!("WAV frame count does not match its header.")); }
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

/// Decode a supported source format to a temporary float WAV, then apply the
/// versioned canonical downmix/resampling pipeline.
pub fn canonicalize_audio(source: &Path, destination: &Path) -> Result<(u64, u64)> {
    let decoded = destination.with_extension("decoded.wav");
    let result = (|| {
        decode_to_float_wav(source, &decoded)?;
        canonicalize_wav(&decoded, destination)
    })();
    let _ = std::fs::remove_file(decoded);
    if result.is_err() {
        let _ = std::fs::remove_file(destination);
    }
    result
}

/// Build or reuse the immutable canonical derivative for a verified source object.
struct RemoveOnDrop(PathBuf);
impl Drop for RemoveOnDrop {
    fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
}

/// Run `use_audio` on a temporary canonical copy of a verified source object.
/// The copy is removed before this returns: no derivative audio is kept.
pub fn with_canonical_audio<T>(
    root: &Path,
    source_digest: &str,
    use_audio: impl FnOnce(&Path, &str) -> Result<T>,
) -> Result<T> {
    if source_digest.len() != 64 || !source_digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(anyhow!("Invalid source SHA-256."));
    }
    let source_digest = source_digest.to_ascii_lowercase();
    let source = root.join(format!("objects/{}/{}", &source_digest[..2], source_digest));
    if sha256_file(&source)? != source_digest {
        return Err(anyhow!("Source object is missing or fails SHA-256 verification."));
    }
    let staging = root.join("preprocessing-staging");
    std::fs::create_dir_all(&staging)?;
    let counter = PREPROCESS_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = RemoveOnDrop(staging.join(format!("canonical-{}-{counter}.wav", std::process::id())));
    canonicalize_audio(&source, &temporary.0)?;
    let canonical_digest = sha256_file(&temporary.0)?;
    use_audio(&temporary.0, &canonical_digest)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canonicalizes_stereo_44100_to_mono_22050_deterministically() {
        let root = std::env::temp_dir().join(format!("canonical-audio-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let source = root.join("stereo.wav");
        let spec = WavSpec { channels: 2, sample_rate: 44_100, bits_per_sample: 16, sample_format: SampleFormat::Int };
        let mut writer = WavWriter::create(&source, spec).unwrap();
        for n in 0..4410i32 {
            writer.write_sample((n % 1000) as i16).unwrap();
            writer.write_sample((n % 1000) as i16).unwrap();
        }
        writer.finalize().unwrap();
        let a = root.join("a.wav");
        let b = root.join("b.wav");
        let (frames_a, _) = canonicalize_wav(&source, &a).unwrap();
        let (frames_b, _) = canonicalize_wav(&source, &b).unwrap();
        assert_eq!(frames_a, 2205);
        assert_eq!(frames_a, frames_b);
        assert_eq!(sha256_file(&a).unwrap(), sha256_file(&b).unwrap());
        let output = WavReader::open(&a).unwrap();
        assert_eq!(output.spec().channels, 1);
        assert_eq!(output.spec().sample_rate, 22_050);
        std::fs::remove_dir_all(root).unwrap();
    }
}
