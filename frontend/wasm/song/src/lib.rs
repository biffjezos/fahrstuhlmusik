//! Transformer generation in the browser, on the CPU, with the model and
//! EnCodec code of `hmmly-ml`.
use fahrstuhlmusik_song::{render, wav_bytes, DEFAULT_TOP_K};
use hmmly_audio::Planar;
use hmmly_ml_audio::{
    artifact,
    codec::EncodecDecoder,
    generate::{CpuEngine, GenerateOptions},
};
use std::ops::ControlFlow;
use wasm_bindgen::prelude::*;

fn error(cause: impl std::fmt::Display) -> JsError {
    JsError::new(&cause.to_string())
}

/// Generate `seconds` of audio and call `piece(wav, frames_so_far)` for each
/// piece. The call returns when the song is done, so run it in a worker.
#[wasm_bindgen]
pub fn generate(
    model: &[u8],
    codec: &[u8],
    seconds: u32,
    temperature: f32,
    seed: u64,
    piece: &js_sys::Function,
) -> Result<(), JsError> {
    let model = artifact::load(model).map_err(error)?;
    let decoder = EncodecDecoder::load(codec).map_err(error)?;
    let mut engine = CpuEngine::new(&model);
    let options = GenerateOptions {
        seconds,
        temperature,
        seed,
        top_k: DEFAULT_TOP_K,
    };
    render(
        &mut engine,
        |frames| {
            let [left, right] = decoder.decode_segment(frames)?;
            Ok(Planar::from_channels(vec![left, right])?)
        },
        options,
        || false,
        |audio, frames| {
            let wav = js_sys::Uint8Array::from(wav_bytes(audio)?.as_slice());
            // A page that stops listening ends the song.
            Ok(match piece.call2(&JsValue::NULL, &wav, &frames.into()) {
                Ok(_) => ControlFlow::Continue(()),
                Err(_) => ControlFlow::Break(()),
            })
        },
    )
    .map_err(error)
}
