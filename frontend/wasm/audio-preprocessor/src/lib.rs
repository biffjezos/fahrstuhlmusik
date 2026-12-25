//! The Spectral model's spectra, computed in the browser by `hmmly-audio`.
use wasm_bindgen::prelude::*;

/// Magnitude frames of `samples`, `window_size / 2 + 1` values each, at most
/// `max_frames` of them; see `hmmly_audio::spectrogram`.
#[wasm_bindgen]
pub fn spectrogram(
    samples: &[f32],
    window_size: usize,
    hop_size: usize,
    max_frames: usize,
) -> Result<Vec<f32>, JsError> {
    hmmly_audio::spectrogram::spectrogram(samples, window_size, hop_size, max_frames)
        .map(|spectra| spectra.values)
        .map_err(|error| JsError::new(&error.to_string()))
}
