use rustfft::{num_complex::Complex, FftPlanner};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn spectrogram(samples: &[f32], window_size: usize, hop_size: usize) -> Vec<f32> {
    if window_size < 8 || hop_size == 0 || samples.len() < window_size {
        return Vec::new();
    }
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(window_size);
    let mut output = Vec::new();
    let mut buffer = vec![Complex { re: 0.0, im: 0.0 }; window_size];
    let bins = window_size / 2 + 1;
    for start in (0..=samples.len()-window_size).step_by(hop_size) {
        for i in 0..window_size {
            let hann = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (window_size-1) as f32).cos();
            buffer[i] = Complex { re: samples[start+i] * hann, im: 0.0 };
        }
        fft.process(&mut buffer);
        for c in buffer.iter().take(bins) {
            output.push((c.norm() / window_size as f32).max(0.0));
        }
    }
    output
}
