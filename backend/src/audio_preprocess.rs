//! Preparing source audio for `EnCodec`. Source objects are never modified.
use anyhow::{anyhow, Result};
use hmmly_audio::Resampler;
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

/// Frames handed to the resampler at a time.
const CHUNK_FRAMES: usize = 4096;
/// The sample rate EnCodec takes; its input is always stereo.
pub const CODEC_INPUT_SAMPLE_RATE: u32 = 48_000;
/// Change this whenever `codec_input_wav` would produce different audio:
/// tokens stored under another version are not reused.
pub const CODEC_INPUT_VERSION: &str = "stereo-48000-hmmly-v2";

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
}
