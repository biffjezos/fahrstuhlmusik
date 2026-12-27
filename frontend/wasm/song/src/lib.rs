//! Generation and tokenizing in the browser, on its CPU or through WebGPU, with
//! the model and `EnCodec` code of `hmmly-ml`. The person names the backend; neither stands
//! in for the other.
use fahrstuhlmusik_song::models::NewModel;
use fahrstuhlmusik_song::{
    render, spectral_wav, stereo, wav_bytes, Report, CODEC_URL, DEFAULT_TOP_K,
};
use hmmly_audio::pcm;
use hmmly_compute::Role;
use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_audio::config::Precision;
use hmmly_ml_audio::{
    artifact,
    codec::{
        EncodecDecoder, EncodecEncoder, SegmentDecoder, SegmentEncoder, Tokenization, INPUT_VERSION,
    },
    generate::{CpuEngine, Engine, GenerateOptions},
    model::Frame,
    spectral::{self, Engine as _, Model},
};
use hmmly_ml_audio_wgpu::{SpectralEngine, WgpuEncodecDecoder, WgpuEncodecEncoder, WgpuEngine};
use std::{ops::ControlFlow, sync::atomic::AtomicBool, time::Duration};
use wasm_bindgen::prelude::*;

fn error(cause: impl std::fmt::Display) -> JsError {
    JsError::new(&cause.to_string())
}

/// Where the computing is done.
enum Backend {
    Cpu,
    Webgpu(Box<WgpuDevice>),
}

async fn open(backend: &str) -> Result<Backend, JsError> {
    match backend {
        "cpu" => Ok(Backend::Cpu),
        "webgpu" => Ok(Backend::Webgpu(Box::new(
            WgpuDevice::request(0).await.map_err(error)?,
        ))),
        _ => Err(error("Choose what computes: CPU or WebGPU.")),
    }
}

/// Why this browser cannot compute through WebGPU; nothing if it can.
#[wasm_bindgen]
pub async fn webgpu_unavailable() -> Option<String> {
    match hmmly_compute_wgpu::detect().await.infer {
        Role::Supported { .. } => None,
        Role::Unsupported { reason } => Some(reason.text),
    }
}

/// Where the EnCodec weights that [`generate`] takes come from.
#[wasm_bindgen]
pub fn codec_url() -> String {
    CODEC_URL.to_owned()
}

/// What a model file says about itself, as JSON: the same as a server lists.
#[wasm_bindgen]
pub fn model_info(model: Vec<u8>) -> Result<String, JsError> {
    let info = fahrstuhlmusik_song::models::describe(&model).map_err(error)?;
    serde_json::to_string(&info).map_err(error)
}

/// The file of a new model, described as the server's initialize route takes
/// it. `precision` is the number format of a Transformer's weights, which the
/// user chooses when there is no server's device to ask.
#[wasm_bindgen]
pub fn new_model(name: &str, model: &str, precision: Option<String>) -> Result<Vec<u8>, JsError> {
    let model: NewModel = serde_json::from_str(model).map_err(error)?;
    let precision = match precision {
        Some(precision) => serde_json::from_value(precision.into()).map_err(error)?,
        None if matches!(model, NewModel::Spectral { .. }) => Precision::Float32,
        None => return Err(error("Choose the precision of the new model.")),
    };
    fahrstuhlmusik_song::models::new_file(name, &model, precision).map_err(error)
}

/// How audio reaches the encoder; the server takes only tokens of its own.
#[wasm_bindgen]
pub fn input_version() -> String {
    INPUT_VERSION.to_owned()
}

/// Tokenize the audio of an upload file with `encoder`, a second at a time.
async fn tokens(
    encoder: impl SegmentEncoder,
    pcm: &[u8],
    progress: &js_sys::Function,
) -> Result<Vec<u8>, JsError> {
    let mut reader = pcm::Reader::new(pcm).map_err(error)?;
    let mut run =
        Tokenization::new(encoder, reader.sample_rate(), reader.channels()).map_err(error)?;
    let mut told = |segments: usize| {
        // A page that stops listening ends the work.
        progress
            .call1(&JsValue::NULL, &JsValue::from(segments as u32))
            .is_ok()
    };
    while let Some(piece) = reader.next_chunk().map_err(error)? {
        run.push(&piece, &mut told).await.map_err(error)?;
    }
    let mut file = Vec::new();
    run.finish(told)
        .await
        .map_err(error)?
        .write(&mut file)
        .map_err(error)?;
    Ok(file)
}

/// The encoder on the chosen backend, its weights read and uploaded once for
/// all the recordings.
#[wasm_bindgen]
pub struct Tokenizer {
    encoder: Ready,
}

enum Ready {
    Cpu(Box<EncodecEncoder>),
    Webgpu(Box<WgpuEncodecEncoder<'static>>),
}

#[wasm_bindgen]
impl Tokenizer {
    pub async fn open(backend: String, codec: Vec<u8>) -> Result<Tokenizer, JsError> {
        // The page drops its stored copy when it sees this prefix.
        let host = EncodecEncoder::load(codec.as_slice())
            .map_err(|cause| error(format!("EnCodec weights: {cause}")))?;
        let encoder = match self::open(&backend).await? {
            Backend::Cpu => Ready::Cpu(Box::new(host)),
            Backend::Webgpu(device) => {
                // The device's encoder borrows the weights for as long as it
                // lives: they are kept until the page ends this worker, which
                // opens one tokenizer.
                let host: &'static EncodecEncoder = Box::leak(Box::new(host));
                let encoder = WgpuEncodecEncoder::new(&device, host)
                    .await
                    .map_err(error)?;
                Ready::Webgpu(Box::new(encoder))
            }
        };
        Ok(Self { encoder })
    }

    /// The token file of a recording's upload file. `progress(segments)` is
    /// called before each second of audio. The CPU does not yield while it
    /// works, so run it in a worker.
    pub async fn tokenize(
        &self,
        pcm: Vec<u8>,
        progress: js_sys::Function,
    ) -> Result<Vec<u8>, JsError> {
        match &self.encoder {
            Ready::Cpu(encoder) => tokens(&**encoder, &pcm, &progress).await,
            Ready::Webgpu(encoder) => tokens(&**encoder, &pcm, &progress).await,
        }
    }
}

/// Run `engine` to the end of the song, handing each piece to `piece`.
async fn song(
    engine: &mut impl Engine,
    decode: impl AsyncFn(&[Frame]) -> anyhow::Result<[Vec<f32>; 2]>,
    options: GenerateOptions,
    piece: &js_sys::Function,
) -> Result<(), JsError> {
    // `std::time` has no clock in the browser.
    let began = js_sys::Date::now();
    let mut samples = 0;
    render(
        engine,
        async |frames| stereo(decode(frames).await?),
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

/// Generate `seconds` of audio with a Transformer on `backend` and call
/// `piece(wav, report)` for each piece, with the report as JSON. The CPU does
/// not yield while it works, so run it in a worker.
#[wasm_bindgen]
pub async fn generate(
    backend: String,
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
    let options = GenerateOptions {
        seconds,
        temperature,
        seed,
        top_k: DEFAULT_TOP_K,
    };
    match open(&backend).await? {
        Backend::Cpu => {
            let decode = async |frames: &[Frame]| Ok(decoder.decode_segment(frames)?);
            song(&mut CpuEngine::new(&model), decode, options, &piece).await
        }
        Backend::Webgpu(device) => {
            let decoder = WgpuEncodecDecoder::new(&device, &decoder)
                .await
                .map_err(error)?;
            let decode = async |frames: &[Frame]| Ok(decoder.decode_segment(frames).await?);
            let mut engine = WgpuEngine::new(&device, &model).await.map_err(error)?;
            song(&mut engine, decode, options, &piece).await
        }
    }
}

/// `seconds` of a Spectral model's audio from `backend`, as a WAV file.
#[wasm_bindgen]
pub async fn generate_spectral(
    backend: String,
    model: Vec<u8>,
    seconds: f32,
    temperature: f32,
) -> Result<Vec<u8>, JsError> {
    let model = Model::load(model.as_slice()).map_err(error)?;
    // Stopping ends the worker.
    let cancel = AtomicBool::new(false);
    let samples = match open(&backend).await? {
        Backend::Cpu => {
            spectral::cpu::generate(&model, seconds, temperature, &cancel).map_err(error)?
        }
        Backend::Webgpu(device) => SpectralEngine::new(&device)
            .await
            .map_err(error)?
            .generate(&model, seconds, temperature, &cancel)
            .await
            .map_err(error)?,
    };
    spectral_wav(samples).map_err(error)
}
