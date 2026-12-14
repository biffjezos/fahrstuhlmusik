use axum::{extract::State, http::{HeaderMap, StatusCode}, response::{IntoResponse, Response}, routing::{get, post}, Json, Router};
use rand::{seq::SliceRandom, Rng};
use serde::{Deserialize, Serialize};
use std::{fs, path::PathBuf, sync::Arc};
use tokio::sync::RwLock;
use tower_http::{cors::{Any, CorsLayer}, limit::RequestBodyLimitLayer};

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
        Self { version: 0, bins: 513, mean: vec![0.0;513], transitions: Vec::new(), frames_learned: 0 }
    }
}
#[derive(Clone)]
struct AppState { model: Arc<RwLock<Model>>, token: Option<String>, path: PathBuf, cuda_device: Option<String> }
#[derive(Deserialize)]
struct TrainRequest { frames: Vec<Vec<f32>>, metadata: Vec<serde_json::Value> }
#[derive(Deserialize)]
struct GenerateRequest { seconds: Option<f32>, temperature: Option<f32> }

fn authorized(headers: &HeaderMap, token: &Option<String>) -> bool {
    match token {
        None => true,
        Some(t) => headers.get("authorization").and_then(|v| v.to_str().ok())
            .map(|v| v == format!("Bearer {t}")).unwrap_or(false)
    }
}
async fn health(State(s): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({"ok":true,"cuda_device":s.cuda_device,"model_version":s.model.read().await.version}))
}
async fn model_get(State(s): State<AppState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &s.token) { return StatusCode::UNAUTHORIZED.into_response(); }
    Json(s.model.read().await.clone()).into_response()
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
        || uploaded.transitions.iter().any(|row|
            row.len() != uploaded.bins ||
            row.iter().any(|v| !v.is_finite())
        )
    {
        return (
            StatusCode::BAD_REQUEST,
            "Invalid model file",
        ).into_response();
    }

    let data = match serde_json::to_vec(&uploaded) {
        Ok(data) => data,
        Err(e) => return (
            StatusCode::BAD_REQUEST,
            e.to_string(),
        ).into_response(),
    };

    if let Some(parent) = s.path.parent() {
        if let Err(e) = fs::create_dir_all(parent) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                e.to_string(),
            ).into_response();
        }
    }

    let temp = s.path.with_extension("json.tmp");

    if let Err(e) = fs::write(&temp, data)
        .and_then(|_| fs::rename(&temp, &s.path))
    {
        let _ = fs::remove_file(&temp);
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
async fn train(State(s): State<AppState>, headers: HeaderMap, Json(req): Json<TrainRequest>) -> Response {
    if !authorized(&headers, &s.token) { return StatusCode::UNAUTHORIZED.into_response(); }
    if req.frames.len() < 2 || req.frames.len() > 20000 { return (StatusCode::BAD_REQUEST, "Expected 2..20000 frames").into_response(); }
    let bins = req.frames[0].len();
    if bins < 2 || bins > 2049 || req.frames.iter().any(|f| f.len()!=bins || f.iter().any(|x| !x.is_finite())) {
        return (StatusCode::BAD_REQUEST, "Invalid spectral frame dimensions or values").into_response();
    }
    let mut m = s.model.write().await;
    if m.bins != bins { *m = Model { bins, mean: vec![0.0;bins], ..Model::default() }; }
    // Online mean spectrum plus a compact set of observed adjacent-frame transitions.
    for frame in &req.frames {
        for (i,v) in frame.iter().enumerate() { m.mean[i] += *v / req.frames.len() as f32; }
    }
    let stride = (req.frames.len()/4096).max(1);
    for pair in req.frames.windows(2).step_by(stride) {
        let a = normalize(&pair[0]);
        let b = normalize(&pair[1]);
        if m.transitions.len() < 8192 { m.transitions.push(a.iter().zip(b.iter()).map(|(x,y)| (x+y)*0.5).collect()); }
    }
    m.frames_learned += req.frames.len();
    m.version += 1;
    let version = m.version;
    let frames_learned = req.frames.len();
    let snapshot = serde_json::to_vec(&*m).unwrap();
    if let Some(parent) = s.path.parent() { let _ = fs::create_dir_all(parent); }
    if let Err(e) = fs::write(&s.path, snapshot) { return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(); }
    Json(serde_json::json!({"ok":true,"version":version,"frames_learned":frames_learned,"metadata_files":req.metadata.len()})).into_response()
}
fn normalize(v: &[f32]) -> Vec<f32> {
    let max = v.iter().copied().fold(0.0f32, f32::max).max(1e-6);
    v.iter().map(|x| x/max).collect()
}
fn hann(n: usize, i: usize) -> f32 { 0.5 - 0.5*(2.0*std::f32::consts::PI*i as f32/(n-1) as f32).cos() }
fn write_wav(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let mut cursor = std::io::Cursor::new(Vec::new());
    {
        let spec = hound::WavSpec { channels:1, sample_rate, bits_per_sample:16, sample_format:hound::SampleFormat::Int };
        let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
        for x in samples { let v = (x.clamp(-1.0,1.0)*i16::MAX as f32) as i16; writer.write_sample(v).unwrap(); }
        writer.finalize().unwrap();
    }
    cursor.into_inner()
}
fn synthesize(m: &Model, seconds: f32, temperature: f32) -> Vec<f32> {
    let nfft = (m.bins-1)*2;
    let hop = nfft/4;
    let frames = ((seconds*22050.0) as usize / hop).clamp(8, 12000);
    let mut rng = rand::thread_rng();
    let mut output = vec![0.0f32; frames*hop+nfft];
    let mut norm = vec![0.0f32; output.len()];
    let mut current = if m.transitions.is_empty() { normalize(&m.mean) } else { m.transitions.choose(&mut rng).unwrap().clone() };
    for frame_idx in 0..frames {
        if !m.transitions.is_empty() && rng.gen::<f32>() < (0.25*temperature.clamp(0.1,2.0)) {
            current = m.transitions.choose(&mut rng).unwrap().clone();
        } else if !m.transitions.is_empty() {
            let target = m.transitions.choose(&mut rng).unwrap();
            for i in 0..current.len() { current[i] = current[i]*0.92 + target[i]*0.08*temperature.clamp(0.1,2.0); }
        }
        let mut spectrum = vec![0.0f32; nfft];
        for k in 0..m.bins {
            let envelope = m.mean.get(k).copied().unwrap_or(0.0).max(0.0);
            let mag = current[k].max(0.0) * (0.2 + envelope.min(3.0)*0.8);
            spectrum[k] = mag;
            if k>0 && k<nfft/2 { spectrum[nfft-k] = mag; }
        }
        // Random-phase inverse DFT. Kept intentionally simple for the baseline.
        let mut time = vec![0.0f32;nfft];
        for t in 0..nfft {
            let mut sum = 0.0;
            for k in 0..m.bins {
                let phase = rng.gen::<f32>()*std::f32::consts::TAU;
                sum += spectrum[k] * (2.0*std::f32::consts::PI*k as f32*t as f32/nfft as f32 + phase).cos();
            }
            time[t] = sum / m.bins as f32;
        }
        let start = frame_idx*hop;
        for i in 0..nfft {
            let w = hann(nfft,i);
            output[start+i] += time[i]*w;
            norm[start+i] += w*w;
        }
    }
    for i in 0..output.len() { if norm[i]>1e-6 { output[i] /= norm[i]; } }
    output
}
async fn generate(State(s): State<AppState>, headers: HeaderMap, Json(req): Json<GenerateRequest>) -> Response {
    if !authorized(&headers, &s.token) { return StatusCode::UNAUTHORIZED.into_response(); }
    let m = s.model.read().await.clone();
    if m.frames_learned == 0 { return (StatusCode::CONFLICT, "Train the model first").into_response(); }
    let seconds = req.seconds.unwrap_or(12.0).clamp(2.0,60.0);
    let temperature = req.temperature.unwrap_or(0.8).clamp(0.1,2.0);
    let audio = synthesize(&m, seconds, temperature);
    let wav = write_wav(&audio,22050);
    ([(axum::http::header::CONTENT_TYPE,"audio/wav"),(axum::http::header::CONTENT_DISPOSITION,"inline; filename=generated.wav")], wav).into_response()
}
#[tokio::main]
async fn main() {
    let data_dir = std::env::var("DATA_DIR").unwrap_or_else(|_| "/app/data".into());
    let path = PathBuf::from(data_dir).join("model.json");
    let model = fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    #[allow(unused_mut)] let mut cuda_device: Option<String> = None;
    #[cfg(feature = "cuda")]
    {
        if cudarc::driver::CudaContext::new(0).is_ok() {
            cuda_device = Some("CUDA device 0 initialized".to_string());
        }
    }
    let state = AppState { model:Arc::new(RwLock::new(model)), token:std::env::var("API_TOKEN").ok(), path, cuda_device };
    let cors = CorsLayer::new().allow_origin(Any).allow_methods(Any).allow_headers(Any);
    let app = Router::new().route("/health",get(health)).route("/model",get(model_get).post(model_post))
        .route("/train",post(train)).route("/generate",post(generate))
        .layer(RequestBodyLimitLayer::new(64*1024*1024)).layer(cors).with_state(state);
    let port = std::env::var("PORT").unwrap_or_else(|_|"8080".into());
    let listener = tokio::net::TcpListener::bind(format!("0.0.0.0:{port}")).await.unwrap();
    println!("Trip-Hop Lab backend listening on {port}");
    axum::serve(listener,app).await.unwrap();
}
