//! The frames the Spectral model learns from, made from a recording's decoded
//! audio while it is processed. The server and the browser both make them here.
use anyhow::{anyhow, Result};
use hmmly_audio::{pcm, spectrogram::SpectralFrames};
use hmmly_ml_audio::spectral::{Preprocessing, SAMPLE_RATE};
use std::io::Read;

/// The preprocessing with a window of `fft_size`, if a model can use it.
pub fn preprocessing(fft_size: u32) -> Result<Preprocessing> {
    let preprocessing = Preprocessing {
        sample_rate: SAMPLE_RATE,
        fft_size,
        hop_size: fft_size / 4,
    };
    preprocessing.bins()?;
    Ok(preprocessing)
}

/// The frames of a recording's upload file, handed to `write` as they are
/// made, one frame after the other in little-endian `f32`. `progress` gets the
/// seconds done and returns false to stop.
pub fn frames_of_pcm(
    source: impl Read,
    preprocessing: &Preprocessing,
    mut write: impl FnMut(&[u8]) -> Result<()>,
    mut progress: impl FnMut(usize) -> bool,
) -> Result<()> {
    let mut reader = pcm::Reader::new(source)?;
    let (rate, channels) = (reader.sample_rate(), reader.channels());
    let mut frames = SpectralFrames::new(
        rate,
        channels,
        preprocessing.sample_rate,
        preprocessing.fft_size as usize,
        preprocessing.hop_size as usize,
    )?;
    let bytes =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let mut read = 0usize;
    while let Some(piece) = reader.next_chunk()? {
        let split: Vec<Vec<f32>> = (0..channels)
            .map(|channel| {
                piece
                    .iter()
                    .skip(channel)
                    .step_by(channels)
                    .copied()
                    .collect()
            })
            .collect();
        let slices: Vec<&[f32]> = split.iter().map(Vec::as_slice).collect();
        write(&bytes(&frames.push(&slices)?.values))?;
        read += piece.len() / channels;
        if !progress(read / rate as usize) {
            return Err(anyhow!("Stopped."));
        }
    }
    write(&bytes(&frames.finish()?.values))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hmmly_audio::spectrogram::spectral_frames;

    #[test]
    fn frames_of_a_file_are_those_of_its_whole_audio() {
        let left: Vec<f32> = (0..30_000u16).map(|i| (f32::from(i) / 9.0).sin()).collect();
        let right: Vec<f32> = left.iter().map(|v| v * 0.5).collect();
        let mut file = pcm::header(44_100, 2, 30_000).unwrap().to_vec();
        file.extend(pcm::interleave(&[&left, &right]).unwrap());
        let preprocessing = preprocessing(512).unwrap();
        let mut made = Vec::new();
        frames_of_pcm(
            file.as_slice(),
            &preprocessing,
            |bytes| {
                made.extend_from_slice(bytes);
                Ok(())
            },
            |_| true,
        )
        .unwrap();
        let whole =
            spectral_frames(&[&left, &right], 44_100, 22_050, 512, 128, usize::MAX).unwrap();
        let expected: Vec<u8> = whole.values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(!made.is_empty());
        assert_eq!(made, expected);
    }
}
