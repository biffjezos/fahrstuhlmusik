//! What the page does with recordings and their dataset, done by `hmmly-media`:
//! the upload format, the Spectral model's input, file names and splits.
use hmmly_audio::{decode::Decoder, pcm, spectrogram};
use hmmly_dataset::{DatasetItem, FilenameKind};
use wasm_bindgen::prelude::*;

mod library;

fn error(error: impl std::fmt::Display) -> JsError {
    JsError::new(&error.to_string())
}

/// The channels of audio given one after the other.
fn split(planar: &[f32], channels: usize) -> Result<Vec<&[f32]>, JsError> {
    if channels == 0 || planar.is_empty() || !planar.len().is_multiple_of(channels) {
        return Err(JsError::new("The audio does not fit its channel count."));
    }
    Ok(planar.chunks_exact(planar.len() / channels).collect())
}

/// The upload file for decoded audio; see `hmmly_audio::pcm::encode`.
#[wasm_bindgen]
pub fn pcm_file(sample_rate: u32, planar: &[f32], channels: usize) -> Result<Vec<u8>, JsError> {
    pcm::encode(sample_rate, &split(planar, channels)?).map_err(error)
}

/// The sample rate, channels and duration of a recording's file as the server
/// will read it, as a JSON object. Fails for a format the server cannot read.
#[wasm_bindgen]
pub fn audio_facts(file: Vec<u8>) -> Result<String, JsError> {
    let mut decoder = Decoder::from_bytes(file).map_err(error)?;
    let (rate, channels) = (decoder.sample_rate(), decoder.channels());
    let mut samples = 0u64;
    while let Some(chunk) = decoder.next_chunk().map_err(error)? {
        samples += chunk.len() as u64;
    }
    let duration_ms = samples / channels.max(1) as u64 * 1000 / u64::from(rate.max(1));
    Ok(
        serde_json::json!({ "sample_rate": rate, "channels": channels, "duration_ms": duration_ms })
            .to_string(),
    )
}

/// The model input made from a recording, `window / 2 + 1` values per frame;
/// see `hmmly_audio::spectrogram::spectral_frames`.
#[wasm_bindgen]
pub fn spectral_frames(
    planar: &[f32],
    channels: usize,
    source_rate: u32,
    target_rate: u32,
    window: usize,
    hop: usize,
    max_frames: usize,
) -> Result<Vec<f32>, JsError> {
    spectrogram::spectral_frames(
        &split(planar, channels)?,
        source_rate,
        target_rate,
        window,
        hop,
        max_frames,
    )
    .map(|spectra| spectra.values)
    .map_err(error)
}

/// What a track's file name says about it, as a JSON object.
#[wasm_bindgen]
pub fn track_metadata(filename: &str) -> Result<String, JsError> {
    let metadata =
        hmmly_dataset::parse_filename_metadata(filename, FilenameKind::Track).map_err(error)?;
    serde_json::to_string(&metadata).map_err(error)
}

/// A file name without folders, extension, quality tags and upload labels.
#[wasm_bindgen]
pub fn clean_stem(filename: &str) -> String {
    hmmly_dataset::clean_stem(filename)
}

/// The manifest items, given as JSON, with 80/10/10 splits assigned.
#[wasm_bindgen]
pub fn assign_splits(items: &str, seed: &str) -> Result<String, JsError> {
    let mut items: Vec<DatasetItem> = serde_json::from_str(items).map_err(error)?;
    hmmly_dataset::assign_splits(&mut items, seed, 0.8, 0.1, 0.1).map_err(error)?;
    serde_json::to_string(&items).map_err(error)
}
