//! Generation and tokenizing in the browser, on its CPU or through WebGPU, with
//! the model and `EnCodec` code of `hmmly-ml`. The person names the backend; neither stands
//! in for the other.
use fahrstuhlmusik_song::models::{NewModel, CPU_PRECISION};
use fahrstuhlmusik_song::spectral::{frames_of_pcm, preprocessing};
use fahrstuhlmusik_song::{
    render, spectral_wav, stereo, wav_bytes, Report, CODEC_URL, DEFAULT_TOP_K,
};
use hmmly_audio::{encodec::Frame as Segment, pcm, Planar};
use hmmly_compute::Role;
use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_audio::config::Precision;
use hmmly_ml_audio::{
    artifact,
    codec::{
        Assembly, EncodecDecoder, EncodecEncoder, SegmentDecoder, SegmentEncoder, Segmenter,
        INPUT_VERSION,
    },
    generate::{CpuEngine, Engine, GenerateOptions},
    model::Frame,
    spectral::{self, Engine as _, Model},
};
use hmmly_ml_audio_wgpu::{SpectralEngine, WgpuEncodecDecoder, WgpuEncodecEncoder, WgpuEngine};
use std::{
    collections::VecDeque, io::Cursor, ops::ControlFlow, sync::atomic::AtomicBool, time::Duration,
};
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

/// The format a new Transformer model is made in where this browser's
/// `backend` computes, as the library says: the same rule the server follows.
#[wasm_bindgen]
pub async fn new_model_precision(backend: String) -> Result<String, JsError> {
    let precision = match backend.as_str() {
        "cpu" => CPU_PRECISION,
        "webgpu" => {
            let caps = hmmly_compute_wgpu::detect().await;
            let card = caps.devices.first().map(|device| device.info.ordinal);
            Precision::for_new_model(&caps, card.as_slice()).map_err(error)?
        }
        _ => return Err(error("Choose what computes: CPU or WebGPU.")),
    };
    match serde_json::to_value(precision).map_err(error)? {
        serde_json::Value::String(name) => Ok(name),
        other => Err(error(format!("Unknown precision {other}."))),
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
        None if matches!(model, NewModel::Spectral { .. }) => CPU_PRECISION,
        None => return Err(error("Choose the precision of the new model.")),
    };
    fahrstuhlmusik_song::models::new_file(name, &model, precision).map_err(error)
}

/// How audio reaches the encoder; the server takes only tokens of its own.
#[wasm_bindgen]
pub fn input_version() -> String {
    INPUT_VERSION.to_owned()
}

/// The Spectral model's frames of a recording's upload file, for a window of
/// `fft_size`: one frame after the other in little-endian `f32`.
#[wasm_bindgen]
pub fn spectral_frames(pcm: Vec<u8>, fft_size: u32) -> Result<Vec<u8>, JsError> {
    let preprocessing = preprocessing(fft_size).map_err(error)?;
    let mut frames = Vec::new();
    frames_of_pcm(
        pcm.as_slice(),
        &preprocessing,
        |bytes| {
            frames.extend_from_slice(bytes);
            Ok(())
        },
        |_| true,
    )
    .map_err(error)?;
    Ok(frames)
}

/// A recording's upload file being cut into the segments the encoder takes,
/// one a second, so that several workers can encode them at once.
#[wasm_bindgen]
pub struct Splitter {
    reader: pcm::Reader<Cursor<Vec<u8>>>,
    /// Until the file is through.
    segmenter: Option<Segmenter>,
    /// From then on.
    assembly: Option<Assembly>,
    ready: VecDeque<Segment>,
}

#[wasm_bindgen]
impl Splitter {
    #[wasm_bindgen(constructor)]
    pub fn new(pcm: Vec<u8>) -> Result<Splitter, JsError> {
        let reader = pcm::Reader::new(Cursor::new(pcm)).map_err(error)?;
        let segmenter = Segmenter::new(reader.sample_rate(), reader.channels()).map_err(error)?;
        Ok(Self {
            reader,
            segmenter: Some(segmenter),
            assembly: None,
            ready: VecDeque::new(),
        })
    }

    /// The next segment, its left and right samples; nothing after the last.
    pub fn next_segment(&mut self) -> Result<Option<js_sys::Array>, JsError> {
        while self.ready.is_empty() {
            let Some(segmenter) = self.segmenter.as_mut() else {
                break;
            };
            if let Some(piece) = self.reader.next_chunk().map_err(error)? {
                self.ready.extend(segmenter.push(&piece).map_err(error)?);
            } else if let Some(segmenter) = self.segmenter.take() {
                let (rest, assembly) = segmenter.finish().map_err(error)?;
                self.ready.extend(rest);
                self.assembly = Some(assembly);
            }
        }
        let Some(segment) = self.ready.pop_front() else {
            return Ok(None);
        };
        (0..2)
            .map(|channel| {
                let samples = segment.samples.channel(channel);
                let samples = samples.ok_or_else(|| error("A segment is not stereo."))?;
                Ok(js_sys::Float32Array::from(samples))
            })
            .collect::<Result<js_sys::Array, _>>()
            .map(Some)
    }

    /// The token file, from the ids of every segment in the order the segments
    /// were handed out.
    pub fn assemble(self, ids: Vec<js_sys::Uint16Array>) -> Result<Vec<u8>, JsError> {
        let assembly = self
            .assembly
            .ok_or_else(|| error("The recording is not through."))?;
        let codes = ids
            .iter()
            .map(|ids| {
                (ids.to_vec().chunks_exact(Frame::default().len()))
                    .map(|frame| Frame::try_from(frame).map_err(error))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut file = Vec::new();
        assembly
            .tokens(codes)
            .map_err(error)?
            .write(&mut file)
            .map_err(error)?;
        Ok(file)
    }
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

    /// The ids of one of [`Splitter`]'s segments. The CPU does not yield while
    /// it works, so run it in a worker.
    pub async fn encode(&self, left: Vec<f32>, right: Vec<f32>) -> Result<Vec<u16>, JsError> {
        let audio = Planar::from_channels(vec![left, right]).map_err(error)?;
        let encoder: &dyn SegmentEncoder = match &self.encoder {
            Ready::Cpu(encoder) => &**encoder,
            Ready::Webgpu(encoder) => &**encoder,
        };
        let frames = encoder.encode_segment(&audio).await.map_err(error)?;
        Ok(frames.concat())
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
