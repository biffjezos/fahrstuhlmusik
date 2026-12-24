//! Deterministic canonical WAV preprocessing. Source objects are never modified.
use crate::audio_decode::decode_to_float_wav;
use anyhow::{anyhow, Result};
use hmmly_audio::Resampler;
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufReader, Read},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static PREPROCESS_COUNTER: AtomicU64 = AtomicU64::new(0);

pub const CANONICAL_SAMPLE_RATE: u32 = 22_050;
pub const CANONICAL_CHANNELS: u16 = 1;
pub const PREPROCESSING_VERSION: &str = "mono-22050-hmmly-v3";
/// Frames handed to the resampler at a time.
const CHUNK_FRAMES: usize = 4096;
/// The sample rate EnCodec takes; its input is always stereo.
pub const CODEC_INPUT_SAMPLE_RATE: u32 = 48_000;
/// Change this whenever `codec_input_wav` would produce different audio:
/// tokens stored under another version are not reused.
pub const CODEC_INPUT_VERSION: &str = "stereo-48000-hmmly-v2";

/// Stream-decode, arithmetic-mean downmix, and resample to mono 22.05 kHz.
/// Works in bounded chunks; output is deterministic for a given source and version.
pub fn canonicalize_wav(source: &Path, destination: &Path) -> Result<(u64, u64)> {
    let mut probe = File::open(source)?;
    let mut magic = [0u8; 8];
    let magic_len = probe.read(&mut magic)?;
    drop(probe);
    if magic_len == 8 && &magic == b"FMSKPCM1" {
        let nonce = PREPROCESS_COUNTER.fetch_add(1, Ordering::Relaxed);
        let decoded_path =
            destination.with_extension(format!("decoded-{}-{nonce}.wav", std::process::id()));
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
    if source_frames == 0 {
        return Err(anyhow!("Source WAV contains no audio frames."));
    }
    let scale = 2f64.powi((spec.bits_per_sample.saturating_sub(1)) as i32);
    let mut samples: Box<dyn Iterator<Item = std::result::Result<f64, hound::Error>> + '_> =
        match spec.sample_format {
            SampleFormat::Int if matches!(spec.bits_per_sample, 8 | 16 | 24 | 32) => Box::new(
                reader
                    .samples::<i32>()
                    .map(move |v| v.map(|x| x as f64 / scale)),
            ),
            SampleFormat::Float if spec.bits_per_sample == 32 => {
                Box::new(reader.samples::<f32>().map(|v| v.map(|x| x as f64)))
            }
            _ => {
                return Err(anyhow!(
                    "Unsupported WAV encoding for canonical preprocessing."
                ))
            }
        };
    let output_spec = WavSpec {
        channels: CANONICAL_CHANNELS,
        sample_rate: CANONICAL_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(destination, output_spec)?;
    let mut resampler = Resampler::new(spec.sample_rate, CANONICAL_SAMPLE_RATE, 1)?;
    let mut channels = Vec::with_capacity(spec.channels as usize);
    let mut chunk = Vec::with_capacity(CHUNK_FRAMES);
    let mut input_frames = 0u64;
    let mut output_frames = 0u64;
    let mut write = |samples: &[f32]| -> Result<()> {
        for value in samples {
            writer.write_sample(
                (f64::from(value.clamp(-1.0, 1.0)) * f64::from(i16::MAX)).round() as i16,
            )?;
        }
        output_frames += samples.len() as u64;
        Ok(())
    };
    loop {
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
        if channels.is_empty() {
            break;
        }
        chunk.push((channels.iter().sum::<f64>() / spec.channels as f64) as f32);
        input_frames += 1;
        if chunk.len() == CHUNK_FRAMES {
            let planar = resampler.push_interleaved(&chunk)?;
            write(planar.channel(0).unwrap_or_default())?;
            chunk.clear();
        }
    }
    if input_frames != source_frames {
        return Err(anyhow!("WAV frame count does not match its header."));
    }
    write(
        resampler
            .push_interleaved(&chunk)?
            .channel(0)
            .unwrap_or_default(),
    )?;
    write(resampler.finish().channel(0).unwrap_or_default())?;
    writer.finalize()?;
    Ok((output_frames, std::fs::metadata(destination)?.len()))
}

/// Resample a mono or stereo float WAV to what EnCodec takes: 48 kHz stereo float.
pub fn codec_input_wav(source: &Path, destination: &Path) -> Result<()> {
    let mut reader = WavReader::new(BufReader::new(File::open(source)?))?;
    let spec = reader.spec();
    if spec.sample_format != SampleFormat::Float || spec.bits_per_sample != 32 {
        return Err(anyhow!("Codec input preparation expects a float WAV."));
    }
    let channels = usize::from(spec.channels);
    let mut resampler = Resampler::new(spec.sample_rate, CODEC_INPUT_SAMPLE_RATE, channels)?;
    let output = WavSpec {
        channels: 2,
        sample_rate: CODEC_INPUT_SAMPLE_RATE,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(destination, output)?;
    let mut write = |planar: hmmly_audio::Planar| -> Result<()> {
        let stereo = planar.into_stereo()?;
        let (left, right) = (
            stereo.channel(0).unwrap_or_default(),
            stereo.channel(1).unwrap_or_default(),
        );
        for (l, r) in left.iter().zip(right) {
            writer.write_sample(*l)?;
            writer.write_sample(*r)?;
        }
        Ok(())
    };
    let mut samples = reader.samples::<f32>();
    loop {
        let chunk = samples
            .by_ref()
            .take(CHUNK_FRAMES * channels)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if chunk.is_empty() {
            break;
        }
        write(resampler.push_interleaved(&chunk)?)?;
    }
    write(resampler.finish())?;
    writer.finalize()?;
    Ok(())
}

pub fn sha256_file(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(buffer.get(..count).unwrap_or_default());
    }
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
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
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
        return Err(anyhow!(
            "Source object is missing or fails SHA-256 verification."
        ));
    }
    let staging = root.join("preprocessing-staging");
    std::fs::create_dir_all(&staging)?;
    let counter = PREPROCESS_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary =
        RemoveOnDrop(staging.join(format!("canonical-{}-{counter}.wav", std::process::id())));
    canonicalize_audio(&source, &temporary.0)?;
    let canonical_digest = sha256_file(&temporary.0)?;
    use_audio(&temporary.0, &canonical_digest)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn codec_input_is_48_khz_stereo() {
        let root = std::env::temp_dir().join(format!("codec-input-wav-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let (source, output) = (root.join("mono.wav"), root.join("codec.wav"));
        let spec = WavSpec {
            channels: 1,
            sample_rate: 44_100,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        };
        let mut writer = WavWriter::create(&source, spec).unwrap();
        for _ in 0..44_100 {
            writer.write_sample(0.25_f32).unwrap();
        }
        writer.finalize().unwrap();
        codec_input_wav(&source, &output).unwrap();
        let mut reader = WavReader::open(&output).unwrap();
        assert_eq!(
            (reader.spec().channels, reader.spec().sample_rate),
            (2, 48_000)
        );
        assert_eq!(reader.duration(), 48_000);
        let samples: Vec<f32> = reader
            .samples::<f32>()
            .map(|sample| sample.unwrap())
            .collect();
        assert!(samples.iter().all(|sample| (sample - 0.25).abs() < 1e-3));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn canonicalizes_stereo_44100_to_mono_22050_deterministically() {
        let root = std::env::temp_dir().join(format!("canonical-audio-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let source = root.join("stereo.wav");
        let spec = WavSpec {
            channels: 2,
            sample_rate: 44_100,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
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
