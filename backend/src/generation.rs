//! Transformer generation: `hmmly-ml` samples frames on the GPU, its EnCodec
//! decoder turns them into audio, and the job stores one WAV file per segment
//! so that a song can be heard while it is being made.
//!
//! A continuous song has no end. It stays a little ahead of the listener, and
//! segments already heard are removed, so it needs no more disk the longer it
//! runs. If nobody fetches it any more, it stops and frees the GPU.
use crate::{
    capabilities::{self, Work},
    claims::{self, Claim, Lease},
    compute::{self, Backend, Device},
    http::api_error,
    jobs::{Kind, Run},
    model_store,
    model_store::safe_id,
    training,
    training::replace,
    transformer, AppState,
};
use anyhow::{anyhow, Context, Result};
use axum::{
    extract::{rejection::JsonRejection, Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use fahrstuhlmusik_song::{render, stereo, wav_bytes, Report, DEFAULT_TOP_K};
use hmmly_audio::Planar;
use hmmly_ml_audio::{
    codec::EncodecDecoder,
    generate::{CpuEngine, Engine, GenerateOptions, MAX_SECONDS, MAX_TEMPERATURE, MIN_TEMPERATURE},
    model::Frame,
};
use hmmly_ml_audio_cuda::CudaEngine;
use hmmly_ml_audio_wgpu::WgpuEngine;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufReader, Write},
    ops::ControlFlow,
    path::PathBuf,
    time::{Duration, Instant},
};

/// How many segments, about a second each, a continuous song is made ahead of
/// the last one fetched.
const AHEAD: usize = 60;
/// A continuous song that nobody has fetched from for this long is stopped.
const IDLE: Duration = Duration::from_secs(600);

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/models/transformer/generate", post(start))
        .route(
            "/models/transformer/generation-jobs/{job_id}",
            get(status).post(cancel),
        )
        .route(
            "/models/transformer/generation-jobs/{job_id}/segments/{index}",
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
    matmul: Option<&'static str>,
    backend: Backend,
    card: u32,
    run: Run,
}

impl Output {
    fn write(&mut self, audio: &Planar) -> Result<()> {
        let bytes = wav_bytes(audio)?;
        let path = self
            .directory
            .join(format!("segment-{}.wav", self.segments));
        replace(&path, |sink| Ok(sink.write_all(&bytes)?))?;
        self.segments += 1;
        self.samples += audio.frames() as u64;
        Ok(())
    }

    fn record(&self, state: &str, seed: u64, error: Option<String>) -> Value {
        let report = Report::new(
            self.frames,
            self.samples,
            self.started.elapsed(),
            self.waited,
        );
        json!({
            "state": state, "seed": seed, "segments": self.segments,
            "seconds": report.seconds, "error": error, "frames": report.frames,
            "elapsed_seconds": report.elapsed_seconds,
            "tokens_per_second": report.tokens_per_second,
            "realtime_factor": report.realtime_factor,
            "matmul": self.matmul,
            "backend": self.backend,
            "card": self.card,
        })
    }

    fn status(&self, seed: u64) -> Result<()> {
        self.run
            .report(self.segments as u64, self.record("running", seed, None))
    }

    /// Record how the song ended.
    fn finish(&self, seed: u64, result: Result<()>) -> Result<()> {
        match result {
            Ok(()) => {
                self.status(seed)?;
                self.run.complete()
            }
            Err(error) => self
                .run
                .fail(self.record("failed", seed, Some(format!("{error:#}")))),
        }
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
        while !self.run.cancelled() && self.segments >= self.fetched() + self.ahead {
            let fetched = self.fetched();
            if fetched != seen.0 {
                seen = (fetched, Instant::now());
            } else if seen.1.elapsed() > self.idle {
                self.abandon()?;
            }
            std::thread::sleep(Duration::from_millis(20).min(self.idle));
        }
        self.waited += began.elapsed();
        if let Some(old) = self.segments.checked_sub(self.ahead + 2) {
            let _ = fs::remove_file(self.directory.join(format!("segment-{old}.wav")));
        }
        Ok(())
    }

    /// Nobody listens any more.
    fn abandon(&self) -> Result<()> {
        self.run.cancel()
    }
}

/// Run the model on `engine` and write the song. Returns early once cancelled.
fn produce(
    engine: &mut impl Engine,
    decode: impl AsyncFn(&[Frame]) -> Result<Planar>,
    options: GenerateOptions,
    output: &mut Output,
) -> Result<()> {
    output.started = Instant::now();
    let watched = output.run.watch();
    pollster::block_on(render(
        engine,
        decode,
        options,
        || watched.cancelled(),
        |audio, frames| {
            output.write(audio)?;
            output.frames = frames;
            // The closing piece comes after the job's last report.
            if !output.run.cancelled() {
                output.status(options.seed)?;
                if options.seconds == 0 {
                    output.keep_pace()?;
                }
            }
            Ok(if output.run.cancelled() {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        },
    ))
}

fn encodec_weights() -> PathBuf {
    std::env::var("ENCODEC_WEIGHTS")
        .map_or_else(|_| "/app/encodec_48khz.safetensors".into(), PathBuf::from)
}

fn run(weights: &[u8], options: GenerateOptions, output: &mut Output) -> Result<()> {
    let model = training::load_model(weights)?;
    let decoder = EncodecDecoder::load(BufReader::new(
        fs::File::open(encodec_weights()).context("Cannot open the EnCodec weights.")?,
    ))?;
    let device = Device::open(output.backend, output.card)?;
    let decoder = device.decoder(&decoder)?;
    let decode = async |frames: &[Frame]| stereo(decoder.decode_segment(frames).await?);
    output.matmul = device.matmul();
    match &device {
        Device::Cpu => produce(&mut CpuEngine::new(&model), decode, options, output),
        Device::Cuda { runtime, matmul } => {
            let mut engine = CudaEngine::with_matmul(runtime, &model, *matmul)?;
            produce(&mut engine, decode, options, output)
        }
        Device::Wgpu(device) => {
            let mut engine = pollster::block_on(WgpuEngine::new(device, &model))?;
            produce(&mut engine, decode, options, output)
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GenerateRequest {
    model_id: String,
    /// What generates.
    backend: Backend,
    card: u32,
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
    payload: std::result::Result<Json<GenerateRequest>, JsonRejection>,
) -> Response {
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
    let (backend, card) = (request.backend, request.card);
    let chosen = match compute::chosen(compute::offers(), backend, &[card]) {
        Ok(chosen) => chosen,
        Err(message) => return compute::invalid(message),
    };
    if model_store::model_id(&request.model_id).is_err() {
        return transformer::invalid_id();
    }
    let (store, name) = (s.jobs.artifacts(), request.model_id.clone());
    let checked = tokio::task::spawn_blocking(move || {
        let weights = model_store::read(store.as_ref(), &name)?.context("No such model.")?;
        let config = model_store::transformer(&weights)?.1;
        chosen
            .iter()
            .try_for_each(|card| capabilities::check_fits(card, &config, Work::Generate))?;
        Ok::<_, anyhow::Error>(weights)
    })
    .await;
    let weights = match checked {
        Ok(Ok(weights)) => weights,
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
    };
    let lease = match Lease::acquire([Claim::on(backend, card), Claim::Song]) {
        Ok(lease) => lease,
        Err(taken) => return claims::busy_response(taken),
    };
    let jobs = jobs_dir(&s);
    let job_id = transformer::new_id("song");
    // Only the newest song is kept; the client saves what it wants to keep.
    let prepared = (|| -> Result<Output> {
        if jobs.exists() {
            fs::remove_dir_all(&jobs)?;
        }
        let directory = jobs.join(&job_id);
        fs::create_dir_all(&directory)?;
        let run = s.jobs.start(
            Kind::Song,
            &job_id,
            json!({"seed": options.seed, "backend": backend, "card": card}),
        )?;
        let output = Output {
            directory,
            segments: 0,
            samples: 0,
            ahead: AHEAD,
            idle: IDLE,
            frames: 0,
            started: Instant::now(),
            waited: Duration::ZERO,
            matmul: None,
            backend,
            card,
            run,
        };
        output.run.begin()?;
        output.status(options.seed)?;
        Ok(output)
    })();
    let mut output = match prepared {
        Ok(output) => output,
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "GENERATION_JOB_CREATE_FAILED",
                format!("{error:#}"),
            )
        }
    };
    tokio::task::spawn_blocking(move || {
        let _lease = lease;
        let result = run(&weights, options, &mut output);
        let recorded = output.finish(options.seed, result);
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

async fn status(State(s): State<AppState>, Path(job_id): Path<String>) -> Response {
    let Some(directory) = job_dir(&s, &job_id) else {
        return transformer::invalid_id();
    };
    // Its audio goes when the next song starts.
    if !directory.is_dir() {
        return transformer::job_not_found();
    }
    transformer::job_status(&s, Kind::Song, &job_id)
}

async fn cancel(State(s): State<AppState>, Path(job_id): Path<String>) -> Response {
    if !safe_id(&job_id) {
        return transformer::invalid_id();
    }
    transformer::cancel_job(&s, Kind::Song, &job_id)
}

async fn segment(
    State(s): State<AppState>,
    Path((job_id, index)): Path<(String, u32)>,
) -> Response {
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
    use hmmly_audio::encodec::STRIDE;
    use hmmly_ml_audio::codec::SEGMENT_FRAMES;
    use hmmly_ml_audio::config::GeneratorConfig;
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
            // What a model made for a Turing card holds; the CPU runs it too.
            precision: hmmly_ml_audio::config::Precision::Float16,
            ..crate::capabilities::example_config()
        };
        let weights = crate::model_store::tests::model_file("tiny", config, 3).unwrap();
        let model = training::load_model(weights.as_slice()).unwrap();
        let options = GenerateOptions {
            seconds: 2,
            temperature: 1.0,
            top_k: 50,
            seed: 9,
        };
        let jobs = crate::jobs::test_jobs(&root.join("store"));
        let mut output = Output {
            directory: root.join("job"),
            segments: 0,
            samples: 0,
            ahead: 2,
            idle: Duration::from_millis(100),
            frames: 0,
            started: Instant::now(),
            waited: Duration::ZERO,
            backend: Backend::Cpu,
            card: 0,
            matmul: None,
            run: jobs.start(Kind::Song, "s", json!({})).unwrap(),
        };
        output.run.begin().unwrap();
        fs::create_dir_all(&output.directory).unwrap();
        produce(
            &mut CpuEngine::new(&model),
            async |frames: &[Frame]| {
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
        output.run.cancel().unwrap();
        let written = output.segments;
        produce(
            &mut CpuEngine::new(&model),
            async |_: &[Frame]| Ok(segment(1)),
            options,
            &mut output,
        )
        .unwrap();
        assert_eq!(output.segments, written);

        // Continuous: it goes on as long as it is listened to, keeping only
        // the newest segments, and stops once nobody fetches any more.
        output.run = jobs.start(Kind::Song, "s", json!({})).unwrap();
        output.run.begin().unwrap();
        let endless = GenerateOptions {
            seconds: 0,
            ..options
        };
        let fetched = output.directory.join("fetched");
        let decoded = std::cell::Cell::new(written);
        produce(
            &mut CpuEngine::new(&model),
            async |_: &[Frame]| {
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
        assert!(output.segments > 10 && output.run.cancelled());
        assert!(!output.directory.join("segment-0.wav").exists());
        assert!(output
            .directory
            .join(format!("segment-{}.wav", output.segments - 2))
            .exists());
        fs::remove_dir_all(root).unwrap();
    }
}
