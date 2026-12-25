//! Transformer generation in the browser, on the CPU, with the model and
//! EnCodec code of `hmmly-ml`.
use fahrstuhlmusik_song::{render, stereo, wav_bytes, Report, CODEC_URL, DEFAULT_TOP_K};
use hmmly_ml_audio::{
    artifact,
    codec::EncodecDecoder,
    generate::{CpuEngine, GenerateOptions},
};
use std::{ops::ControlFlow, time::Duration};
use wasm_bindgen::prelude::*;

fn error(cause: impl std::fmt::Display) -> JsError {
    JsError::new(&cause.to_string())
}

/// Where the EnCodec weights that [`generate`] takes come from.
#[wasm_bindgen]
pub fn codec_url() -> String {
    CODEC_URL.to_owned()
}

/// Generate `seconds` of audio and call `piece(wav, report)` for each piece,
/// with the report as JSON. The CPU does not yield while it works, so run it
/// in a worker.
#[wasm_bindgen]
pub async fn generate(
    model: Vec<u8>,
    codec: Vec<u8>,
    seconds: u32,
    temperature: f32,
    seed: u64,
    piece: js_sys::Function,
) -> Result<(), JsError> {
    let model = artifact::load(model.as_slice()).map_err(error)?;
    // The page drops its stored copy when it sees this prefix.
    let decoder = EncodecDecoder::load(codec.as_slice())
        .map_err(|cause| error(format!("EnCodec weights: {cause}")))?;
    let mut engine = CpuEngine::new(&model);
    let options = GenerateOptions {
        seconds,
        temperature,
        seed,
        top_k: DEFAULT_TOP_K,
    };
    // `std::time` has no clock in the browser.
    let began = js_sys::Date::now();
    let mut samples = 0;
    render(
        &mut engine,
        |frames| stereo(decoder.decode_segment(frames)?),
        options,
        || false,
        |audio, frames| {
            let wav = js_sys::Uint8Array::from(wav_bytes(audio)?.as_slice());
            samples += audio.frames() as u64;
            let elapsed = Duration::from_secs_f64((js_sys::Date::now() - began).max(0.0) / 1000.0);
            let report = Report::new(frames, samples, elapsed, Duration::ZERO);
            let report = JsValue::from_str(&serde_json::to_string(&report)?);
            // A page that stops listening ends the song.
            Ok(match piece.call2(&JsValue::NULL, &wav, &report) {
                Ok(_) => ControlFlow::Continue(()),
                Err(_) => ControlFlow::Break(()),
            })
        },
    )
    .await
    .map_err(error)
}
