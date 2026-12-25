//! Bounded decoding of source audio into float WAV.
use anyhow::{anyhow, Result};
use hmmly_audio::{decode::Decoder, pcm};
use hound::{SampleFormat, WavSpec, WavWriter};
use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};
const MAX_DECODED_AUDIO_BYTES: u64 = 2 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
pub struct DecodedAudioInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
}

fn decode_fmsk_pcm(source: &Path, destination: &Path) -> Result<DecodedAudioInfo> {
    let mut reader = pcm::Reader::new(BufReader::new(File::open(source)?))?;
    let info = DecodedAudioInfo {
        sample_rate: reader.sample_rate(),
        channels: u16::try_from(reader.channels())?,
        frames: reader.frames(),
    };
    let spec = WavSpec {
        channels: info.channels,
        sample_rate: info.sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(destination, spec)?;
    while let Some(chunk) = reader.next_chunk()? {
        for sample in chunk {
            writer.write_sample(sample)?;
        }
    }
    writer.finalize()?;
    Ok(info)
}

/// Decode an uploaded source into a temporary float WAV, chunk by chunk, and
/// describe it. `hmmly-audio` reads the upload format and the containers.
pub fn decode_to_float_wav(source: &Path, destination: &Path) -> Result<DecodedAudioInfo> {
    let mut magic = Vec::new();
    File::open(source)?.take(8).read_to_end(&mut magic)?;
    if magic == pcm::MAGIC {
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
        let bytes = pcm::encode(8_000, &[&[0.25, 0.75], &[-0.5, -1.0]]).unwrap();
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
