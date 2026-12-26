//! Decoding source audio into the upload format on disk, piece by piece, so
//! that neither its length nor its decoded size is bounded by anything but the
//! storage.
use anyhow::{Context, Result};
use hmmly_audio::{decode::Decoder, pcm};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

#[derive(Debug, Clone, Copy)]
pub struct DecodedAudioInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
}

fn check_pcm(source: &Path, destination: &Path) -> Result<DecodedAudioInfo> {
    let mut reader = pcm::Reader::new(BufReader::new(File::open(source)?))?;
    let info = DecodedAudioInfo {
        sample_rate: reader.sample_rate(),
        channels: u16::try_from(reader.channels())?,
        frames: reader.frames(),
    };
    // Read whole: a damaged or incomplete file is refused here.
    while reader.next_chunk()?.is_some() {}
    std::fs::copy(source, destination).context("Cannot stage the audio.")?;
    Ok(info)
}

/// Decode an uploaded source into a temporary file in the upload format and
/// describe it. `hmmly-audio` reads that format and the containers.
pub fn decode_to_pcm(source: &Path, destination: &Path) -> Result<DecodedAudioInfo> {
    let mut magic = Vec::new();
    File::open(source)?.take(8).read_to_end(&mut magic)?;
    if magic == pcm::MAGIC {
        return check_pcm(source, destination);
    }
    let mut decoder = Decoder::open(source)?;
    let sample_rate = decoder.sample_rate();
    let channels = decoder.channels();
    let mut writer = BufWriter::new(File::create(destination)?);
    let failed = "Cannot store the decoded audio.";
    // The header needs the number of frames, known at the end.
    writer.write_all(&[0; pcm::HEADER_BYTES]).context(failed)?;
    let mut frames = 0u64;
    while let Some(chunk) = decoder.next_chunk()? {
        let split: Vec<Vec<f32>> = (0..channels)
            .map(|channel| {
                chunk
                    .iter()
                    .skip(channel)
                    .step_by(channels)
                    .copied()
                    .collect()
            })
            .collect();
        let slices: Vec<&[f32]> = split.iter().map(Vec::as_slice).collect();
        writer
            .write_all(&pcm::interleave(&slices)?)
            .context(failed)?;
        frames += (chunk.len() / channels) as u64;
    }
    let header = pcm::header(sample_rate, channels, frames)?;
    writer.seek(SeekFrom::Start(0)).context(failed)?;
    writer.write_all(&header).context(failed)?;
    writer.flush().context(failed)?;
    Ok(DecodedAudioInfo {
        sample_rate,
        channels: u16::try_from(channels)?,
        frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hound::{SampleFormat, WavSpec, WavWriter};

    fn read(path: &Path) -> Vec<f32> {
        let mut reader = pcm::Reader::new(BufReader::new(File::open(path).unwrap())).unwrap();
        let mut samples = Vec::new();
        while let Some(chunk) = reader.next_chunk().unwrap() {
            samples.extend(chunk);
        }
        samples
    }

    #[test]
    fn decodes_wav_incrementally_to_float_audio() {
        let root = std::env::temp_dir().join(format!("audio-decode-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let source = root.join("source.wav");
        let output = root.join("decoded.pcm");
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

        let info = decode_to_pcm(&source, &output).unwrap();
        assert_eq!(info.sample_rate, 16_000);
        assert_eq!(info.channels, 2);
        assert_eq!(info.frames, 1600);
        let samples = read(&output);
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
        let output = root.join("decoded.pcm");
        let samples = [0.25f32, -0.5, 0.75, -1.0];
        let mut bytes = pcm::header(8_000, 2, 2).unwrap().to_vec();
        bytes.extend(pcm::interleave(&[&[0.25, 0.75], &[-0.5, -1.0]]).unwrap());
        std::fs::write(&source, bytes).unwrap();
        let info = decode_to_pcm(&source, &output).unwrap();
        assert_eq!(info.sample_rate, 8_000);
        assert_eq!(info.channels, 2);
        assert_eq!(info.frames, 2);
        assert_eq!(read(&output), samples.to_vec());
        std::fs::remove_dir_all(root).unwrap();
    }
}
