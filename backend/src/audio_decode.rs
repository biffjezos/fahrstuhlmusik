//! Bounded packet-by-packet decoding for the supported source audio formats.
use anyhow::{anyhow, Result};
use hound::{SampleFormat, WavSpec, WavWriter};
use std::{fs::File, path::Path};
const MAX_DECODED_AUDIO_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_DURATION_SECONDS: u64 = 3_600;

use symphonia::{
    core::{
        audio::SampleBuffer,
        codecs::{DecoderOptions, CODEC_TYPE_NULL},
        errors::Error as SymphoniaError,
        formats::FormatOptions,
        io::{MediaSourceStream, MediaSourceStreamOptions},
        meta::MetadataOptions,
        probe::Hint,
    },
    default::{get_codecs, get_probe},
};

#[derive(Debug, Clone, Copy)]
pub struct DecodedAudioInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
}

/// Decode supported compressed/uncompressed audio into a temporary float WAV.
/// Packets are decoded and written incrementally; the recording is never
/// accumulated in memory. The returned metadata describes the decoded source.
pub fn decode_to_float_wav(source: &Path, destination: &Path) -> Result<DecodedAudioInfo> {
    let file = File::open(source)?;
    let stream = MediaSourceStream::new(Box::new(file), MediaSourceStreamOptions::default());
    let mut hint = Hint::new();
    if let Some(extension) = source.extension().and_then(|value| value.to_str()) {
        hint.with_extension(extension);
    }
    let probed = get_probe().format(
        &hint,
        stream,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    ).map_err(|error| anyhow!("Unsupported or invalid audio container: {error}"))?;
    let mut format = probed.format;
    let track = format.default_track().ok_or_else(|| anyhow!("Audio file has no default track."))?;
    if track.codec_params.codec == CODEC_TYPE_NULL {
        return Err(anyhow!("Audio file uses an unsupported codec."));
    }
    let track_id = track.id;
    let params = track.codec_params.clone();
    let sample_rate = params.sample_rate.ok_or_else(|| anyhow!("Audio stream does not declare a sample rate."))?;
    let channels = params.channels.ok_or_else(|| anyhow!("Audio stream does not declare channel layout."))?.count() as u16;
    if !(8_000..=192_000).contains(&sample_rate) || channels == 0 || channels > 8 {
        return Err(anyhow!("Decoded audio must be 8–192 kHz with 1–8 channels."));
    }
    let mut decoder = get_codecs().make(&params, &DecoderOptions::default())
        .map_err(|error| anyhow!("Unsupported audio codec: {error}"))?;
    let spec = WavSpec { channels, sample_rate, bits_per_sample: 32, sample_format: SampleFormat::Float };
    let mut writer = WavWriter::create(destination, spec)?;
    let mut frames = 0u64;

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(error)) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(error) => return Err(anyhow!("Failed while reading audio packet: {error}")),
        };
        if packet.track_id() != track_id { continue; }
        let decoded = decoder.decode(&packet)
            .map_err(|error| anyhow!("Failed to decode audio packet: {error}"))?;
        let decoded_spec = *decoded.spec();
        let packet_channels = decoded_spec.channels.count() as u16;
        if decoded_spec.rate != sample_rate || packet_channels != channels {
            return Err(anyhow!("Audio stream changed sample rate or channel layout during decoding."));
        }
        let mut samples = SampleBuffer::<f32>::new(decoded.capacity() as u64, decoded_spec);
        samples.copy_interleaved_ref(decoded);
        let interleaved = samples.samples();
        if interleaved.is_empty() {
            continue;
        }
        if !interleaved.len().is_multiple_of(channels as usize) {
            return Err(anyhow!("Decoder produced an incomplete audio frame."));
        }
        let packet_frames = (interleaved.len() / channels as usize) as u64;
        let next_frames = frames.checked_add(packet_frames)
            .ok_or_else(|| anyhow!("Decoded audio frame count overflow."))?;
        let decoded_bytes = next_frames
            .saturating_mul(channels as u64)
            .saturating_mul(std::mem::size_of::<f32>() as u64);
        if next_frames > sample_rate as u64 * MAX_DURATION_SECONDS + sample_rate as u64 / 10
            || decoded_bytes > MAX_DECODED_AUDIO_BYTES
        {
            return Err(anyhow!("Decoded audio exceeds the one-hour duration or 2 GiB staging limit."));
        }
        for sample in interleaved {
            if !sample.is_finite() {
                return Err(anyhow!("Audio contains a non-finite decoded sample."));
            }
            writer.write_sample(*sample)?;
        }
        frames = next_frames;
    }
    if frames == 0 {
        return Err(anyhow!("Audio stream contains no decoded samples."));
    }
    writer.finalize()?;
    Ok(DecodedAudioInfo { sample_rate, channels, frames })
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
        let spec = WavSpec { channels: 2, sample_rate: 16_000, bits_per_sample: 16, sample_format: SampleFormat::Int };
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
        let samples = decoded.samples::<f32>().collect::<std::result::Result<Vec<_>, _>>().unwrap();
        assert_eq!(samples.len(), 3200);
        assert!(samples[0] > 0.0);
        assert!(samples[1] < 0.0);
        assert_ne!(samples[0], samples[1], "left and right channels must remain distinct");
        std::fs::remove_dir_all(root).unwrap();
    }
}
