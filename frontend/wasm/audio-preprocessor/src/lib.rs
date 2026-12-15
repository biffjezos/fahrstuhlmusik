
use rustfft::{num_complex::Complex, FftPlanner};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn spectrogram(
    samples: &[f32],
    window_size: usize,
    hop_size: usize,
    max_frames: usize,
) -> Vec<f32> {
    if window_size < 8
        || hop_size == 0
        || max_frames == 0
        || samples.len() < window_size
    {
        return Vec::new();
    }

    let total_frames =
        1 + (samples.len() - window_size) / hop_size;

    let stride = total_frames
        .div_ceil(max_frames)
        .max(1);

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(window_size);

    let bins = window_size / 2 + 1;
    let mut output = Vec::with_capacity(
        total_frames.div_ceil(stride) * bins
    );

    let mut buffer =
        vec![Complex { re: 0.0, im: 0.0 }; window_size];

    for frame in 0..total_frames {
        if frame % stride != 0 {
            continue;
        }

        let start = frame * hop_size;

        for i in 0..window_size {
            let hann = 0.5
                - 0.5 * (
                    2.0 * std::f32::consts::PI
                    * i as f32
                    / (window_size - 1) as f32
                ).cos();

            buffer[i] = Complex {
                re: samples[start + i] * hann,
                im: 0.0,
            };
        }

        fft.process(&mut buffer);

        for c in buffer.iter().take(bins) {
            output.push((c.norm() / window_size as f32).max(0.0));
        }
    }

    output
}


/// Encode interleaved mono/stereo float PCM as a little-endian 16-bit PCM WAV.
#[wasm_bindgen]
pub fn encode_wav(samples: &[f32], sample_rate: u32, channels: u32) -> Vec<u8> {
    if !(channels == 1 || channels == 2)
        || !(8_000..=192_000).contains(&sample_rate)
        || samples.is_empty()
        || !samples.len().is_multiple_of(channels as usize)
    {
        return Vec::new();
    }

    let Some(data_len) = samples.len().checked_mul(2) else {
        return Vec::new();
    };
    if data_len > (u32::MAX as usize).saturating_sub(36) {
        return Vec::new();
    }

    let data_len_u32 = data_len as u32;
    let block_align = (channels * 2) as u16;
    let byte_rate = sample_rate * channels * 2;
    let mut output = Vec::with_capacity(44 + data_len);

    output.extend_from_slice(b"RIFF");
    output.extend_from_slice(&(36_u32 + data_len_u32).to_le_bytes());
    output.extend_from_slice(b"WAVE");
    output.extend_from_slice(b"fmt ");
    output.extend_from_slice(&16_u32.to_le_bytes());
    output.extend_from_slice(&1_u16.to_le_bytes());
    output.extend_from_slice(&(channels as u16).to_le_bytes());
    output.extend_from_slice(&sample_rate.to_le_bytes());
    output.extend_from_slice(&byte_rate.to_le_bytes());
    output.extend_from_slice(&block_align.to_le_bytes());
    output.extend_from_slice(&16_u16.to_le_bytes());
    output.extend_from_slice(b"data");
    output.extend_from_slice(&data_len_u32.to_le_bytes());

    for sample in samples {
        let value = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let pcm = if value < 0.0 {
            (value * 32768.0).round() as i16
        } else {
            (value * 32767.0).round() as i16
        };
        output.extend_from_slice(&pcm.to_le_bytes());
    }

    output
}

#[cfg(test)]
mod wav_tests {
    use super::encode_wav;

    #[test]
    fn encodes_interleaved_pcm16_wav() {
        let wav = encode_wav(&[0.0, -1.0, 1.0, 0.5], 8_000, 1);
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 8_000);
        assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 8);
        assert_eq!(i16::from_le_bytes(wav[44..46].try_into().unwrap()), 0);
        assert_eq!(i16::from_le_bytes(wav[46..48].try_into().unwrap()), i16::MIN);
        assert_eq!(i16::from_le_bytes(wav[48..50].try_into().unwrap()), i16::MAX);
    }

    #[test]
    fn rejects_invalid_channel_layouts() {
        assert!(encode_wav(&[0.0], 44_100, 3).is_empty());
    }
}
