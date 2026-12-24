//! Transformer generation: `hmmly-ml` samples frames on the GPU, its EnCodec
//! decoder turns them into audio, and the job stores one WAV file per segment
//! so that a song can be heard while it is being made.
//!
//! A continuous song has no end. It stays a little ahead of the listener, and
//! segments already heard are removed, so it needs no more disk the longer it
//! runs. If nobody fetches it any more, it stops and frees the GPU.
use crate::{
    capabilities::{self, Work},
    http::{api_error, require_token},
    model_store,
    neural_artifact::{self, safe_id},
    training::replace,
    transformer::{self, GpuLease},
    AppState,
};
use anyhow::{anyhow, Context, Result};
use axum::{
    extract::{rejection::JsonRejection, Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use hmmly_audio::{encodec::Joiner, wav, Planar};
use hmmly_compute_cuda::CudaRuntime;
use hmmly_ml_audio::{
    artifact::{self, MusicTransformer},
    codec::{EncodecDecoder, SEGMENT_FRAMES},
    config::CODEBOOKS,
    generate::{generate, Engine, GenerateOptions, MAX_SECONDS, MAX_TEMPERATURE, MIN_TEMPERATURE},
    model::Frame,
};
use hmmly_ml_audio_cuda::CudaEncodecDecoder;
use hmmly_ml_audio_cuda::{CudaEngine, Matmul};
use serde::Deserialize;
use serde_json::json;
use std::{
    fs,
    io::{BufReader, Write},
    ops::ControlFlow,
    path::{Path as FsPath, PathBuf},
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

/// How many segments, about a second each, a continuous song is made ahead of
/// the last one fetched.
const AHEAD: usize = 60;
/// A continuous song that nobody has fetched from for this long is stopped.
const IDLE: Duration = Duration::from_secs(600);
const SAMPLE_RATE: u32 = 48_000;
/// The most frequent tokens to sample from, when the client names none.
const DEFAULT_TOP_K: usize = 250;

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/models/transformer/generate", post(start))
        .route(
            "/models/transformer/generation-jobs/:job_id",
            get(status).post(cancel),
        )
        .route(
            "/models/transformer/generation-jobs/:job_id/segments/:index",
            get(segment),
        )
}

/// Where a job's segments and status go.
struct Output {
    directory: PathBuf,
    segments: usize,
    samples: u64,
    ahead: usize,
    idle: Duration,
    frames: usize,
    /// Since generation began, and how much of that was spent waiting for the
    /// listener; the speed leaves the waiting out.
    started: Instant,
    waited: Duration,
    matmul: &'static str,
}

impl Output {
    fn write(&mut self, audio: &Planar) -> Result<()> {
        let mut bytes = Vec::new();
        wav::write(&mut bytes, audio, SAMPLE_RATE, wav::SampleFormat::Pcm16)?;
        let path = self
            .directory
            .join(format!("segment-{}.wav", self.segments));
        replace(&path, |sink| Ok(sink.write_all(&bytes)?))?;
        self.segments += 1;
        self.samples += audio.frames() as u64;
        Ok(())
    }

    fn status(&self, state: &str, seed: u64, error: Option<String>) -> Result<()> {
        let seconds = self.samples as f64 / f64::from(SAMPLE_RATE);
        let busy = self
            .started
            .elapsed()
            .saturating_sub(self.waited)
            .as_secs_f64();
        let rate = |amount: f64| (self.frames > 0 && busy > 0.0).then(|| amount / busy);
        transformer::write_json(
            &self.directory.join("status.json"),
            &json!({
                "state": state, "seed": seed, "segments": self.segments,
                "seconds": seconds, "error": error, "frames": self.frames,
                "elapsed_seconds": self.started.elapsed().as_secs_f64(),
                "tokens_per_second": rate((self.frames * CODEBOOKS) as f64),
                "realtime_factor": rate(seconds),
                "matmul": self.matmul,
            }),
        )
    }

    /// How many segments the client has fetched.
    fn fetched(&self) -> usize {
        fs::read_to_string(self.directory.join("fetched"))
            .ok()
            .and_then(|text| text.parse::<usize>().ok())
            .map_or(0, |last| last + 1)
    }

    /// Wait until the listener is close enough, then drop what was heard.
    fn keep_pace(&mut self) -> Result<()> {
        let began = Instant::now();
        let mut seen = (self.fetched(), Instant::now());
        while !self.cancel_requested() && self.segments >= self.fetched() + self.ahead {
            let fetched = self.fetched();
            if fetched != seen.0 {
                seen = (fetched, Instant::now());
            } else if seen.1.elapsed() > self.idle {
                fs::write(self.directory.join("cancel"), b"abandoned")?;
            }
            std::thread::sleep(Duration::from_millis(20).min(self.idle));
        }
        self.waited += began.elapsed();
        if let Some(old) = self.segments.checked_sub(self.ahead + 2) {
            let _ = fs::remove_file(self.directory.join(format!("segment-{old}.wav")));
        }
        Ok(())
    }

    fn cancel_requested(&self) -> bool {
        self.directory.join("cancel").exists()
    }
}

/// Run the model on `engine` and write the song. Returns early once cancelled.
fn produce(
    engine: &mut impl Engine,
    decode: impl Fn(&[Frame]) -> Result<Planar>,
    options: GenerateOptions,
    output: &mut Output,
) -> Result<()> {
    let mut joiner = Joiner::new(engine.model().decode_scale())?;
    let mut waiting: Vec<Frame> = Vec::new();
    let mut failure = None;
    output.started = Instant::now();
    let cancel = AtomicBool::new(false);
    generate(engine, options, &cancel, |frames| {
        waiting.extend_from_slice(frames);
        let step = (|| -> Result<()> {
            while waiting.len() >= SEGMENT_FRAMES && !output.cancel_requested() {
                let segment: Vec<Frame> = waiting.drain(..SEGMENT_FRAMES).collect();
                let audio = joiner.push(&decode(&segment)?)?;
                output.write(&audio)?;
                output.frames += SEGMENT_FRAMES;
                output.status("running", options.seed, None)?;
                if options.seconds == 0 {
                    output.keep_pace()?;
                }
            }
            Ok(())
        })();
        match step {
            Ok(()) if !output.cancel_requested() => ControlFlow::Continue(()),
            Ok(()) => ControlFlow::Break(()),
            Err(error) => {
                failure = Some(error);
                ControlFlow::Break(())
            }
        }
    })?;
    if let Some(error) = failure {
        return Err(error);
    }
    let tail = joiner.finish()?;
    if tail.frames() > 0 {
        output.write(&tail)?;
    }
    Ok(())
}

fn encodec_weights() -> PathBuf {
    std::env::var("ENCODEC_WEIGHTS")
        .map_or_else(|_| "/app/encodec_48khz.safetensors".into(), PathBuf::from)
}

fn load_model(path: &FsPath) -> Result<MusicTransformer> {
    let file = fs::File::open(path).context("Cannot open the model weights.")?;
    Ok(artifact::load(BufReader::new(file))?)
}

fn run(model_path: &FsPath, options: GenerateOptions, output: &mut Output) -> Result<()> {
    let model = load_model(model_path)?;
    let decoder = EncodecDecoder::load(BufReader::new(
        fs::File::open(encodec_weights()).context("Cannot open the EnCodec weights.")?,
    ))?;
    let runtime = CudaRuntime::new(0)?;
    let decoder = CudaEncodecDecoder::new(&runtime, &decoder)?;
    let matmul = Matmul::best(&runtime)?;
    output.matmul = matmul.name();
    let mut engine = CudaEngine::with_matmul(&runtime, &model, matmul)?;
    produce(
        &mut engine,
        |frames| {
            let [left, right] = decoder.decode_segment(frames)?;
            Ok(Planar::from_channels(vec![left, right])?)
        },
        options,
        output,
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GenerateRequest {
    model_id: String,
    /// 0 generates until cancelled.
    seconds: u32,
    temperature: f32,
    top_k: Option<usize>,
    seed: Option<u64>,
}

impl GenerateRequest {
    fn options(&self) -> Result<GenerateOptions> {
        if self.seconds > MAX_SECONDS
            || !(MIN_TEMPERATURE..=MAX_TEMPERATURE).contains(&self.temperature)
        {
            return Err(anyhow!("Allowed: up to {MAX_SECONDS} seconds, or 0 for continuous, temperature {MIN_TEMPERATURE}-{MAX_TEMPERATURE}."));
        }
        let top_k = self.top_k.unwrap_or(DEFAULT_TOP_K);
        if top_k > 1024 {
            return Err(anyhow!("top_k is at most 1024."));
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        Ok(GenerateOptions {
            seconds: self.seconds,
            temperature: self.temperature,
            top_k,
            // Below 2^53, so that the browser can repeat it exactly.
            seed: self
                .seed
                .unwrap_or(now.as_micros() as u64 & ((1 << 53) - 1)),
        })
    }
}

fn jobs_dir(state: &AppState) -> PathBuf {
    state.dataset_dir.join("generation-jobs")
}

async fn start(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<GenerateRequest>, JsonRejection>,
) -> Response {
    require_token!(s, headers);
    let request = match payload {
        Ok(Json(value)) => value,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", error.to_string()),
    };
    let options = match request.options() {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "INVALID_GENERATION_SETTINGS",
                error.to_string(),
            )
        }
    };
    if !safe_id(&request.model_id) {
        return transformer::invalid_id();
    }
    let model_path = match model_store::file(&s.dataset_dir, &request.model_id) {
        Ok(path) => path,
        Err(_) => return transformer::invalid_id(),
    };
    let artifact = model_path.clone();
    let checked = tokio::task::spawn_blocking(move || {
        let manifest = neural_artifact::validate(&artifact, None)?;
        capabilities::check_fits(
            capabilities::detect_gpu().as_ref(),
            &manifest.config,
            Work::Generate,
        )
    })
    .await;
    match checked {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            return api_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "TRANSFORMER_MODEL_NOT_USABLE",
                format!("{error:#}"),
            )
        }
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "GENERATION_CHECK_FAILED",
                format!("{error:#}"),
            )
        }
    }
    let Some(lease) = GpuLease::acquire() else {
        return transformer::gpu_busy_response();
    };
    let jobs = jobs_dir(&s);
    let job_id = transformer::new_id("song");
    let mut output = Output {
        directory: jobs.join(&job_id),
        segments: 0,
        samples: 0,
        ahead: AHEAD,
        idle: IDLE,
        frames: 0,
        started: Instant::now(),
        waited: Duration::ZERO,
        matmul: "",
    };
    // Only the newest song is kept; the client saves what it wants to keep.
    let prepared = (|| -> Result<()> {
        if jobs.exists() {
            fs::remove_dir_all(&jobs)?;
        }
        fs::create_dir_all(&output.directory)?;
        output.status("running", options.seed, None)
    })();
    if let Err(error) = prepared {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "GENERATION_JOB_CREATE_FAILED",
            format!("{error:#}"),
        );
    }
    tokio::task::spawn_blocking(move || {
        let _lease = lease;
        let result = run(&model_path, options, &mut output);
        let recorded = match result {
            Ok(()) if output.cancel_requested() => output.status("cancelled", options.seed, None),
            Ok(()) => output.status("completed", options.seed, None),
            Err(error) => output.status("failed", options.seed, Some(format!("{error:#}"))),
        };
        if let Err(error) = recorded {
            eprintln!("Cannot record the generation result: {error:#}");
        }
    });
    (
        StatusCode::ACCEPTED,
        Json(json!({"job_id": job_id, "seed": options.seed})),
    )
        .into_response()
}

fn job_dir(state: &AppState, job_id: &str) -> Option<PathBuf> {
    safe_id(job_id).then(|| jobs_dir(state).join(job_id))
}

async fn status(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(job_id): Path<String>,
) -> Response {
    require_token!(s, headers);
    let Some(directory) = job_dir(&s, &job_id) else {
        return transformer::invalid_id();
    };
    match transformer::job_status(&directory) {
        Some(status) => Json(status).into_response(),
        None => api_error(
            StatusCode::NOT_FOUND,
            "JOB_NOT_FOUND",
            "Job does not exist.",
        ),
    }
}

async fn cancel(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(job_id): Path<String>,
) -> Response {
    require_token!(s, headers);
    let Some(directory) = job_dir(&s, &job_id) else {
        return transformer::invalid_id();
    };
    transformer::request_cancel(&directory)
}

async fn segment(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path((job_id, index)): Path<(String, u32)>,
) -> Response {
    require_token!(s, headers);
    let Some(directory) = job_dir(&s, &job_id) else {
        return transformer::invalid_id();
    };
    // What a continuous song paces itself by.
    if directory.is_dir() {
        if let Err(error) = fs::write(directory.join("fetched"), index.to_string()) {
            eprintln!("Cannot record the fetched segment: {error}");
        }
    }
    transformer::file_response(directory.join(format!("segment-{index}.wav")), "audio/wav").await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator_architecture::GeneratorConfig;
    use hmmly_audio::encodec::STRIDE;
    use hmmly_ml_audio::generate::CpuEngine;

    fn segment(seed: u64) -> Planar {
        let channel = |offset: u64| {
            (0..48_000u64)
                .map(|i| (((i * 7 + seed * 131 + offset) % 199) as f32 - 99.0) / 100.0)
                .collect::<Vec<_>>()
        };
        Planar::from_channels(vec![channel(0), channel(5)]).unwrap()
    }

    /// A model made by this app loads in hmmly-ml and yields audio files.
    #[test]
    fn an_initialized_model_generates_segments() {
        let root = std::env::temp_dir().join(format!("generation-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let config = GeneratorConfig {
            layers: 2,
            hidden_size: 128,
            attention_heads: 8,
            feed_forward_size: 256,
            context_frames: 300,
            chunk_frames: 100,
            memory_tokens: 8,
            ..GeneratorConfig::default()
        };
        let receipt = neural_artifact::initialize(&root, "tiny", config, 3).unwrap();
        let model = load_model(FsPath::new(&receipt.artifact_path)).unwrap();
        let options = GenerateOptions {
            seconds: 2,
            temperature: 1.0,
            top_k: 50,
            seed: 9,
        };
        let mut output = Output {
            directory: root.join("job"),
            segments: 0,
            samples: 0,
            ahead: 2,
            idle: Duration::from_millis(100),
            frames: 0,
            started: Instant::now(),
            waited: Duration::ZERO,
            matmul: "",
        };
        fs::create_dir_all(&output.directory).unwrap();
        produce(
            &mut CpuEngine::new(&model),
            |frames| {
                assert_eq!(frames.len(), SEGMENT_FRAMES);
                Ok(segment(1))
            },
            options,
            &mut output,
        )
        .unwrap();
        // Two segments and the tail of the last.
        assert_eq!(output.segments, 3);
        assert_eq!(output.samples, (STRIDE + 48_000) as u64);
        assert!(fs::read(output.directory.join("segment-0.wav"))
            .unwrap()
            .starts_with(b"RIFF"));
        fs::write(output.directory.join("cancel"), b"").unwrap();
        let written = output.segments;
        produce(
            &mut CpuEngine::new(&model),
            |_| Ok(segment(1)),
            options,
            &mut output,
        )
        .unwrap();
        assert_eq!(output.segments, written);

        // Continuous: it goes on as long as it is listened to, keeping only
        // the newest segments, and stops once nobody fetches any more.
        fs::remove_file(output.directory.join("cancel")).unwrap();
        let endless = GenerateOptions {
            seconds: 0,
            ..options
        };
        let fetched = output.directory.join("fetched");
        let decoded = std::cell::Cell::new(written);
        produce(
            &mut CpuEngine::new(&model),
            |_| {
                if decoded.get() < 10 {
                    fs::write(&fetched, (decoded.get() - 1).to_string()).unwrap();
                }
                decoded.set(decoded.get() + 1);
                Ok(segment(1))
            },
            endless,
            &mut output,
        )
        .unwrap();
        assert!(output.segments > 10 && output.cancel_requested());
        assert!(!output.directory.join("segment-0.wav").exists());
        assert!(output
            .directory
            .join(format!("segment-{}.wav", output.segments - 2))
            .exists());
        fs::remove_dir_all(root).unwrap();
    }
}
