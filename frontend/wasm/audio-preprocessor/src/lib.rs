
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
