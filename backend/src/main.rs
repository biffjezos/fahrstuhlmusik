
use anyhow::{anyhow, Result};
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json,
    Router,
};
use cudarc::{
    driver::{CudaContext, CudaFunction, LaunchConfig, PushKernelArg},
    nvrtc::compile_ptx,
};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::PathBuf,
    sync::Arc,
};
use tokio::sync::RwLock;
use tower_http::{
    cors::{Any, CorsLayer},
    limit::RequestBodyLimitLayer,
};

const CUDA_SOURCE: &str = r#"

#include <math.h>

__device__ unsigned int hash_u32(unsigned int x) {
    x ^= x >> 16;
    x *= 0x7feb352d;
    x ^= x >> 15;
    x *= 0x846ca68b;
    x ^= x >> 16;
    return x;
}

__device__ float random01(unsigned int x) {
    return (float)hash_u32(x) / 4294967295.0f;
}

__device__ float hann_window(int n, int i) {
    return 0.5f - 0.5f *
        cosf(6.28318530718f * (float)i / (float)(n - 1));
}

// Each GPU thread calculates one frequency bin.
extern "C" __global__ void train_mean(
    float* output,
    const float* frames,
    const float* old_mean,
    int frame_count,
    int bins,
    int old_count
) {
    int bin = blockIdx.x * blockDim.x + threadIdx.x;

    if (bin >= bins) return;

    float sum = old_mean[bin] * (float)old_count;

    for (int f = 0; f < frame_count; ++f) {
        sum += frames[f * bins + bin];
    }

    output[bin] = sum / (float)(old_count + frame_count);
}

// Each GPU thread calculates one adjacent-frame transition.
extern "C" __global__ void train_transitions(
    float* output,
    const float* frames,
    int frame_count,
    int bins,
    int stride,
    int pair_count
) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;

    if (pair >= pair_count) return;

    int first = pair * stride;
    int second = first + 1;

    if (second >= frame_count) return;

    float max_a = 1e-6f;
    float max_b = 1e-6f;

    for (int b = 0; b < bins; ++b) {
        max_a = fmaxf(max_a, frames[first * bins + b]);
        max_b = fmaxf(max_b, frames[second * bins + b]);
    }

    for (int b = 0; b < bins; ++b) {
        float a = frames[first * bins + b] / max_a;
        float c = frames[second * bins + b] / max_b;

        output[pair * bins + b] = (a + c) * 0.5f;
    }
}

// One GPU thread generates each spectral coefficient.
extern "C" __global__ void generate_spectra(
    float* output,
    const float* mean,
    const float* transitions,
    int bins,
    int frame_count,
    int transition_count,
    float temperature
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= frame_count * bins) return;

    int frame = index / bins;
    int bin = index % bins;

    float value = mean[bin];

    if (transition_count > 0) {
        unsigned int seed = (unsigned int)frame + 12345u;

        int a = (int)(hash_u32(seed) % transition_count);
        int b = (int)(hash_u32(seed + 98765u) % transition_count);

        float first = transitions[a * bins + bin];
        float second = transitions[b * bins + bin];

        value = first * 0.92f
              + second * 0.08f * temperature;
    }

    float envelope = fmaxf(mean[bin], 0.0f);

    output[index] =
        fmaxf(value, 0.0f) *
        (0.2f + fminf(envelope, 3.0f) * 0.8f);
}

// GPU inverse spectral reconstruction and overlap-add.
// Each thread produces one output audio sample.
extern "C" __global__ void synthesize_audio(
    float* output,
    const float* spectra,
    int bins,
    int frame_count,
    int nfft,
    int hop
) {
    int sample = blockIdx.x * blockDim.x + threadIdx.x;

    int total_samples = frame_count * hop + nfft;

    if (sample >= total_samples) return;

    int first_frame = max(0, (sample - nfft + 1) / hop);
    int last_frame = min(sample / hop, frame_count - 1);

    float sum = 0.0f;
    float normalization = 0.0f;

    for (int frame = first_frame; frame <= last_frame; ++frame) {
        int position = sample - frame * hop;

        if (position < 0 || position >= nfft) continue;

        float time_sample = 0.0f;

        for (int k = 0; k < bins; ++k) {
            float magnitude = spectra[frame * bins + k];

            unsigned int seed =
                (unsigned int)(frame * 104729 + k * 7919 + 1);

            float phase =
                random01(seed) * 6.28318530718f;

            float angle =
                6.28318530718f *
                (float)k * (float)position / (float)nfft
                + phase;

            time_sample += magnitude * cosf(angle);
        }

        time_sample /= (float)bins;

        float window = hann_window(nfft, position);

        sum += time_sample * window;
        normalization += window * window;
    }

    output[sample] =
        normalization > 1e-6f
        ? sum / normalization
        : 0.0f;
}

"#;

#[derive(Clone, Serialize, Deserialize)]
struct Model {
    version: u64,
    bins: usize,
    mean: Vec<f32>,
    transitions: Vec<Vec<f32>>,
    frames_learned: usize,
}

impl Default for Model {
    fn default() -> Self {
        Self {
            version: 0,
            bins: 513,
            mean: vec![0.0; 513],
            transitions: Vec::new(),
            frames_learned: 0,
        }
    }
}

#[derive(Deserialize)]
struct TrainRequest {
    frames: Vec<Vec<f32>>,
    metadata: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct GenerateRequest {
    seconds: Option<f32>,
    temperature: Option<f32>,
}

struct GpuEngine {
    context: Arc<CudaContext>,
    _module: Arc<cudarc::driver::CudaModule>,
    train_mean: CudaFunction,
    train_transitions: CudaFunction,
    generate_spectra: CudaFunction,
    synthesize_audio: CudaFunction,
}

impl GpuEngine {
    fn new() -> Result<Self> {
        // CUDA is mandatory. Startup fails if no device is available.
        let context = CudaContext::new(0)
            .map_err(|e| anyhow!("CUDA initialization failed: {e}"))?;

        let ptx = compile_ptx(CUDA_SOURCE)
            .map_err(|e| anyhow!("NVRTC compilation failed: {e}"))?;

        let module = context.load_module(ptx)?;

        let train_mean = module.load_function("train_mean")?;
        let train_transitions =
            module.load_function("train_transitions")?;

        let generate_spectra =
            module.load_function("generate_spectra")?;

        let synthesize_audio =
            module.load_function("synthesize_audio")?;

        Ok(Self {
            context,
            _module: module,
            train_mean,
            train_transitions,
            generate_spectra,
            synthesize_audio,
        })
    }

    fn train(
        &self,
        model: &mut Model,
        frames: &[Vec<f32>],
    ) -> Result<()> {
        let bins = model.bins;

        let frame_count = frames.len();

        let flat: Vec<f32> = frames
            .iter()
            .flat_map(|f| f.iter().copied())
            .collect();

        let frame_count_i = frame_count as i32;
        let bins_i = bins as i32;
        let old_count = model.frames_learned as i32;

        let stride = (frame_count / 4096).max(1);

        let pair_count = if model.transitions.len() >= 8192 {
            0
        } else {
            ((frame_count - 1 + stride - 1) / stride)
                .min(8192 - model.transitions.len())
        };

        let stream = self.context.default_stream();

        // Upload training material to the GPU.
        let frames_dev = stream.clone_htod(&flat)?;
        let old_mean_dev = stream.clone_htod(&model.mean)?;

        // GPU mean calculation.
        let mut mean_dev = stream.alloc_zeros::<f32>(bins)?;

        let mut builder = stream.launch_builder(&self.train_mean);

        builder.arg(&mut mean_dev);
        builder.arg(&frames_dev);
        builder.arg(&old_mean_dev);
        builder.arg(&frame_count_i);
        builder.arg(&bins_i);
        builder.arg(&old_count);

        unsafe {
            builder.launch(LaunchConfig::for_num_elems(bins as u32))?;
        }

        // GPU transition calculation.
        if pair_count > 0 {
            let pair_count_i = pair_count as i32;
            let stride_i = stride as i32;

            let mut transitions_dev =
                stream.alloc_zeros::<f32>(pair_count * bins)?;

            let mut builder =
                stream.launch_builder(&self.train_transitions);

            builder.arg(&mut transitions_dev);
            builder.arg(&frames_dev);
            builder.arg(&frame_count_i);
            builder.arg(&bins_i);
            builder.arg(&stride_i);
            builder.arg(&pair_count_i);

            unsafe {
                builder.launch(
                    LaunchConfig::for_num_elems(pair_count as u32)
                )?;
            }

            // Only transfer the completed model representation back.
            let new_transitions: Vec<f32> =
                stream.clone_dtoh(&transitions_dev)?;

            for row in new_transitions.chunks_exact(bins) {
                model.transitions.push(row.to_vec());
            }
        }

        model.mean = stream.clone_dtoh(&mean_dev)?;

        model.frames_learned += frame_count;
        model.version += 1;

        Ok(())
    }

    fn generate(
        &self,
        model: &Model,
        seconds: f32,
        temperature: f32,
    ) -> Result<Vec<f32>> {
        let bins = model.bins;

        let nfft = (bins - 1) * 2;
        let hop = nfft / 4;

        let frame_count = (
            (seconds * 22050.0) as usize / hop
        ).clamp(8, 12000);

        let total_samples = frame_count * hop + nfft;

        let bins_i = bins as i32;
        let frames_i = frame_count as i32;
        let nfft_i = nfft as i32;
        let hop_i = hop as i32;
        let transitions_i = model.transitions.len() as i32;

        let stream = self.context.default_stream();

        let mean_dev = stream.clone_htod(&model.mean)?;

        let transitions_flat: Vec<f32> =
            if model.transitions.is_empty() {
                vec![0.0]
            } else {
                model.transitions.iter()
                    .flat_map(|row| row.iter().copied())
                    .collect()
            };

        let transitions_dev =
            stream.clone_htod(&transitions_flat)?;

        // All generated spectral coefficients are calculated on CUDA.
        let mut spectra_dev =
            stream.alloc_zeros::<f32>(frame_count * bins)?;

        let mut builder =
            stream.launch_builder(&self.generate_spectra);

        builder.arg(&mut spectra_dev);
        builder.arg(&mean_dev);
        builder.arg(&transitions_dev);
        builder.arg(&bins_i);
        builder.arg(&frames_i);
        builder.arg(&transitions_i);
        builder.arg(&temperature);

        unsafe {
            builder.launch(
                LaunchConfig::for_num_elems(
                    (frame_count * bins) as u32
                )
            )?;
        }

        // Inverse spectral reconstruction and overlap-add on CUDA.
        let mut audio_dev =
            stream.alloc_zeros::<f32>(total_samples)?;

        let samples_i = total_samples as i32;

        let mut builder =
            stream.launch_builder(&self.synthesize_audio);

        builder.arg(&mut audio_dev);
        builder.arg(&spectra_dev);
        builder.arg(&bins_i);
        builder.arg(&frames_i);
        builder.arg(&nfft_i);
        builder.arg(&hop_i);

        unsafe {
            builder.launch(
                LaunchConfig::for_num_elems(samples_i as u32)
            )?;
        }

        // Transfer final PCM to the CPU only for WAV serialization.
        Ok(stream.clone_dtoh(&audio_dev)?)
    }
}

#[derive(Clone)]
struct AppState {
    model: Arc<RwLock<Model>>,
    gpu: Arc<GpuEngine>,
    token: Option<String>,
    path: PathBuf,
}

fn authorized(headers: &HeaderMap, token: &Option<String>) -> bool {
    match token {
        None => true,
        Some(t) => headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .map(|v| v == format!("Bearer {t}"))
            .unwrap_or(false),
    }
}

async fn health(State(s): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "ok": true,
        "cuda_device": "CUDA device 0",
        "cuda_required": true,
        "model_version": s.model.read().await.version
    }))
}

async fn model_get(
    State(s): State<AppState>,
    headers: HeaderMap,
) -> Response {
    if !authorized(&headers, &s.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    Json(s.model.read().await.clone()).into_response()
}

async fn persist_model(state: &AppState, model: &Model) -> Result<()> {
    if let Some(parent) = state.path.parent() {
        fs::create_dir_all(parent)?;
    }

    let data = serde_json::to_vec(model)?;

    let temp = state.path.with_extension("json.tmp");

    fs::write(&temp, data)?;
    fs::rename(&temp, &state.path)?;

    Ok(())
}

async fn model_post(
    State(s): State<AppState>,
    headers: HeaderMap,
    Json(uploaded): Json<Model>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    if uploaded.bins < 2
        || uploaded.bins > 2049
        || uploaded.mean.len() != uploaded.bins
        || uploaded.transitions.len() > 8192
        || uploaded.mean.iter().any(|v| !v.is_finite())
        || uploaded.transitions.iter().any(|row| {
            row.len() != uploaded.bins
                || row.iter().any(|v| !v.is_finite())
        })
    {
        return (
            StatusCode::BAD_REQUEST,
            "Invalid model file",
        ).into_response();
    }

    if let Err(e) = persist_model(&s, &uploaded).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            e.to_string(),
        ).into_response();
    }

    let version = uploaded.version;
    let frames = uploaded.frames_learned;

    *s.model.write().await = uploaded;

    Json(serde_json::json!({
        "ok": true,
        "version": version,
        "frames_learned": frames
    })).into_response()
}

async fn train(
    State(s): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<TrainRequest>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    if req.frames.len() < 2 || req.frames.len() > 20000 {
        return (
            StatusCode::BAD_REQUEST,
            "Expected 2..20000 frames",
        ).into_response();
    }

    let bins = req.frames[0].len();

    if bins < 2
        || bins > 2049
        || req.frames.iter().any(|f| {
            f.len() != bins || f.iter().any(|x| !x.is_finite())
        })
    {
        return (
            StatusCode::BAD_REQUEST,
            "Invalid spectral frame dimensions or values",
        ).into_response();
    }

    let mut model = s.model.write().await;

    if model.bins != bins {
        *model = Model {
            bins,
            mean: vec![0.0; bins],
            ..Model::default()
        };
    }

    // The actual numerical training runs exclusively on CUDA.
    if let Err(e) = s.gpu.train(&mut model, &req.frames) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("CUDA training failed: {e}"),
        ).into_response();
    }

    let version = model.version;
    let frames_learned = req.frames.len();

    if let Err(e) = persist_model(&s, &model).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Model persistence failed: {e}"),
        ).into_response();
    }

    Json(serde_json::json!({
        "ok": true,
        "version": version,
        "frames_learned": frames_learned,
        "metadata_files": req.metadata.len(),
        "device": "CUDA"
    })).into_response()
}

fn write_wav(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let mut cursor = std::io::Cursor::new(Vec::new());

    {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };

        let mut writer =
            hound::WavWriter::new(&mut cursor, spec).unwrap();

        for x in samples {
            let v = (x.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            writer.write_sample(v).unwrap();
        }

        writer.finalize().unwrap();
    }

    cursor.into_inner()
}

async fn generate(
    State(s): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<GenerateRequest>,
) -> Response {
    if !authorized(&headers, &s.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    let model = s.model.read().await.clone();

    if model.frames_learned == 0 {
        return (
            StatusCode::CONFLICT,
            "Train the model first",
        ).into_response();
    }

    let seconds = req.seconds.unwrap_or(12.0).clamp(2.0, 60.0);
    let temperature = req.temperature.unwrap_or(0.8).clamp(0.1, 2.0);

    let audio = match s.gpu.generate(&model, seconds, temperature) {
        Ok(audio) => audio,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("CUDA generation failed: {e}"),
            ).into_response();
        }
    };

    let wav = write_wav(&audio, 22050);

    (
        [
            (axum::http::header::CONTENT_TYPE, "audio/wav"),
            (
                axum::http::header::CONTENT_DISPOSITION,
                "inline; filename=generated.wav",
            ),
        ],
        wav,
    ).into_response()
}

#[tokio::main]
async fn main() {
    // CUDA initialization is deliberately performed before starting HTTP.
    // No CPU fallback is permitted.
    let gpu = Arc::new(
        GpuEngine::new().expect(
            "FATAL: CUDA initialization or kernel compilation failed. \
             A working NVIDIA GPU, driver and NVRTC installation are required."
        )
    );

    println!("CUDA initialized. GPU-only computation enabled.");

    let data_dir =
        std::env::var("DATA_DIR").unwrap_or_else(|_| "/app/data".into());

    let path = PathBuf::from(data_dir).join("model.json");

    let model = fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();

    let state = AppState {
        model: Arc::new(RwLock::new(model)),
        gpu,
        token: std::env::var("API_TOKEN").ok(),
        path,
    };

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        .route("/health", get(health))
        .route("/model", get(model_get).post(model_post))
        .route("/train", post(train))
        .route("/generate", post(generate))
        .layer(RequestBodyLimitLayer::new(64 * 1024 * 1024))
        .layer(cors)
        .with_state(state);

    let port = std::env::var("PORT")
        .unwrap_or_else(|_| "8080".into());

    let listener = tokio::net::TcpListener::bind(
        format!("0.0.0.0:{port}")
    )
    .await
    .unwrap();

    println!("CUDA-only Trip-Hop Lab backend listening on {port}");

    axum::serve(listener, app).await.unwrap();
}
