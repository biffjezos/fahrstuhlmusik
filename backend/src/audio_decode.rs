//! Bounded decoding of source audio into float WAV.
use anyhow::{anyhow, Result};
use hmmly_audio::decode::Decoder;
use hound::{SampleFormat, WavSpec, WavWriter};
use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};
const MAX_DECODED_AUDIO_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_DURATION_SECONDS: u64 = 3_600;

#[derive(Debug, Clone, Copy)]
pub struct DecodedAudioInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
}

fn decode_fmsk_pcm(source: &Path, destination: &Path) -> Result<DecodedAudioInfo> {
    let mut file = BufReader::new(File::open(source)?);
    let mut header = [0u8; 32];
    file.read_exact(&mut header)?;
    if &header[..8] != b"FMSKPCM1" {
        return Err(anyhow!("Invalid Fahrstuhlmusik PCM header."));
    }
    let sample_rate = u32::from_le_bytes(header[8..12].try_into()?);
    let channels = u16::from_le_bytes(header[12..14].try_into()?);
    let encoding = u16::from_le_bytes(header[14..16].try_into()?);
    let frames = u64::from_le_bytes(header[16..24].try_into()?);
    let payload_bytes = u64::from_le_bytes(header[24..32].try_into()?);
    let expected_payload = frames
        .checked_mul(channels as u64)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| anyhow!("Fahrstuhlmusik PCM payload size overflow."))?;
    if !(8_000..=192_000).contains(&sample_rate)
        || channels == 0
        || channels > 2
        || encoding != 1
        || frames == 0
        || frames > sample_rate as u64 * MAX_DURATION_SECONDS
        || payload_bytes != expected_payload
    {
        return Err(anyhow!(
            "Unsupported or invalid Fahrstuhlmusik PCM metadata."
        ));
    }
    let total_bytes = std::fs::metadata(source)?.len();
    if total_bytes != 32u64.saturating_add(payload_bytes) {
        return Err(anyhow!(
            "Fahrstuhlmusik PCM payload length does not match its header."
        ));
    }
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(destination, spec)?;
    let mut remaining = payload_bytes;
    let mut buffer = vec![0u8; 64 * 1024];
    while remaining > 0 {
        let amount = remaining.min(buffer.len() as u64) as usize;
        // `amount` is at most the buffer's length.
        let (part, _) = buffer.split_at_mut(amount);
        file.read_exact(part)?;
        let (samples, remainder) = part.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(anyhow!(
                "Fahrstuhlmusik PCM payload is not aligned to float32 samples."
            ));
        }
        for bytes in samples {
            let sample = f32::from_le_bytes(*bytes);
            if !sample.is_finite() {
                return Err(anyhow!("Fahrstuhlmusik PCM contains a non-finite sample."));
            }
            writer.write_sample(sample)?;
        }
        remaining -= amount as u64;
    }
    writer.finalize()?;
    Ok(DecodedAudioInfo {
        sample_rate,
        channels,
        frames,
    })
}

/// Decode an uploaded source into a temporary float WAV, chunk by chunk, and
/// describe it. Containers are read by `hmmly-audio`; only the app's own
/// FMSKPCM1 upload format is read here.
pub fn decode_to_float_wav(source: &Path, destination: &Path) -> Result<DecodedAudioInfo> {
    let mut magic = Vec::new();
    File::open(source)?.take(8).read_to_end(&mut magic)?;
    if magic == b"FMSKPCM1" {
        return decode_fmsk_pcm(source, destination);
    }
    let mut decoder = Decoder::open(source)?;
    let sample_rate = decoder.sample_rate();
    let channels = decoder.channels() as u16;
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(destination, spec)?;
    let mut samples = 0u64;
    while let Some(chunk) = decoder.next_chunk()? {
        samples += chunk.len() as u64;
        if samples * 4 > MAX_DECODED_AUDIO_BYTES {
            return Err(anyhow!("Decoded audio exceeds the 2 GiB staging limit."));
        }
        for sample in chunk {
            writer.write_sample(sample)?;
        }
    }
    writer.finalize()?;
    Ok(DecodedAudioInfo {
        sample_rate,
        channels,
        frames: samples / u64::from(channels),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hound::{WavReader, WavSpec, WavWriter};

    #[test]
    fn decodes_wav_incrementally_to_float_audio() {
        let root = std::env::temp_dir().join(format!("audio-decode-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let source = root.join("source.wav");
        let output = root.join("decoded.wav");
        let spec = WavSpec {
            channels: 2,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut writer = WavWriter::create(&source, spec).unwrap();
        for _ in 0..1600 {
            writer.write_sample(8192i16).unwrap();
            writer.write_sample(-8192i16).unwrap();
        }
        writer.finalize().unwrap();

        let info = decode_to_float_wav(&source, &output).unwrap();
        assert_eq!(info.sample_rate, 16_000);
        assert_eq!(info.channels, 2);
        assert_eq!(info.frames, 1600);
        let decoded = WavReader::open(output).unwrap();
        assert_eq!(decoded.spec().sample_format, SampleFormat::Float);
        assert_eq!(decoded.duration(), 1600);
        let mut decoded = decoded;
        let samples = decoded
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(samples.len(), 3200);
        assert!(samples[0] > 0.0);
        assert!(samples[1] < 0.0);
        assert_ne!(
            samples[0], samples[1],
            "left and right channels must remain distinct"
        );
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn decodes_fahrstuhlmusik_pcm_container() {
        let root = std::env::temp_dir().join(format!("audio-decode-fmsk-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let source = root.join("source.fmsk");
        let output = root.join("decoded.wav");
        let samples = [0.25f32, -0.5, 0.75, -1.0];
        let mut bytes = vec![0u8; 32 + samples.len() * 4];
        bytes[..8].copy_from_slice(b"FMSKPCM1");
        bytes[8..12].copy_from_slice(&8_000u32.to_le_bytes());
        bytes[12..14].copy_from_slice(&2u16.to_le_bytes());
        bytes[14..16].copy_from_slice(&1u16.to_le_bytes());
        bytes[16..24].copy_from_slice(&2u64.to_le_bytes());
        bytes[24..32].copy_from_slice(&((samples.len() * 4) as u64).to_le_bytes());
        for (index, sample) in samples.iter().enumerate() {
            bytes[32 + index * 4..36 + index * 4].copy_from_slice(&sample.to_le_bytes());
        }
        std::fs::write(&source, bytes).unwrap();
        let info = decode_to_float_wav(&source, &output).unwrap();
        assert_eq!(info.sample_rate, 8_000);
        assert_eq!(info.channels, 2);
        assert_eq!(info.frames, 2);
        let mut reader = WavReader::open(&output).unwrap();
        let decoded = reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(decoded, samples.to_vec());
        std::fs::remove_dir_all(root).unwrap();
    }
}
