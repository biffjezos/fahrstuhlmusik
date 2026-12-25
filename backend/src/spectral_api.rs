//! Spectral training and generation routes. Frames arrive as raw
//! little-endian `f32`, one frame after the other.

use crate::{
    cards,
    claims::{self, Claim, Lease},
    http::{api_error, MAX_BODY_BYTES},
    model_store, AppState,
};
use anyhow::Result;
use axum::{
    body::{to_bytes, Body},
    extract::{rejection::JsonRejection, Path, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
    Json, Router,
};
use hmmly_compute_cuda::CudaRuntime;
use hmmly_ml_audio::spectral::{Engine as _, Frames, Model, Preprocessing, SAMPLE_RATE};
use hmmly_ml_audio_cuda::SpectralEngine;
use hmmly_ml_session::SessionError;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

/// One engine for each card a request has chosen, built on first use.
#[derive(Default)]
pub(crate) struct GpuEngines(Mutex<HashMap<u32, Arc<SpectralEngine>>>);

impl GpuEngines {
    fn on(&self, card: u32) -> Result<Arc<SpectralEngine>> {
        let mut engines = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(engine) = engines.get(&card) {
            return Ok(engine.clone());
        }
        let engine = Arc::new(SpectralEngine::new(&CudaRuntime::new(card)?)?);
        engines.insert(card, engine.clone());
        Ok(engine)
    }
}

/// Sets the flag when the request is dropped, which is when its client has
/// gone: the card stops at its next launch.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Run card work off the request threads.
async fn blocking(work: impl FnOnce() -> Response + Send + 'static) -> Response {
    tokio::task::spawn_blocking(work)
        .await
        .unwrap_or_else(|error| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "SPECTRAL_TASK_FAILED",
                format!("{error:#}"),
            )
        })
}

#[derive(Deserialize)]
struct CreateTrainingSessionRequest {
    model_id: String,
    /// The card that trains.
    card: u32,
    preprocessing: serde_json::Value,
}

#[derive(Clone, Serialize)]
pub(crate) struct TrainingSession {
    preprocessing: Preprocessing,
    model_id: String,
    card: u32,
}

/// The stored Spectral model `id`, or `None` if there is no model of that name.
fn stored(state: &AppState, id: &str) -> Result<Option<Model>> {
    model_store::read(state.jobs.artifacts().as_ref(), id)?
        .map(|bytes| Ok(Model::load(bytes.as_slice())?))
        .transpose()
}

/// Store the model as its next version and drop the one before: a batch is
/// no revision to keep.
fn keep(state: &AppState, name: &str, bytes: &[u8]) -> Result<()> {
    let store = state.jobs.artifacts();
    let version = model_store::add_version(store.as_ref(), name, bytes)?;
    if version > 1 {
        match store.delete_version(&model_store::model_id(name)?, version - 1) {
            Ok(()) | Err(SessionError::NotFound) => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct GenerateRequest {
    model_id: String,
    /// The card that generates.
    card: u32,
    seconds: Option<f32>,
    temperature: Option<f32>,
}

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/training-sessions", post(create_training_session))
        .route("/training-sessions/{session_id}/frames", post(train))
        .route("/generate", post(generate))
}

async fn create_training_session(
    State(s): State<AppState>,
    payload: std::result::Result<Json<CreateTrainingSessionRequest>, JsonRejection>,
) -> Response {
    let Json(request) = match payload {
        Ok(value) => value,
        Err(error) => {
            return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", format!("{error}"))
        }
    };
    if let Err(message) = cards::chosen(cards::detected(), &[request.card]) {
        return cards::invalid(message);
    }
    let invalid =
        |error: String| api_error(StatusCode::BAD_REQUEST, "INVALID_PREPROCESSING", error);
    let preprocessing: Preprocessing = match serde_json::from_value(request.preprocessing) {
        Ok(preprocessing) => preprocessing,
        Err(error) => return invalid(error.to_string()),
    };
    if let Err(error) = preprocessing.bins() {
        return invalid(error.to_string());
    }
    // Refuse a name that holds something else before any frames are sent.
    if let Err(error) = stored(&s, &request.model_id) {
        return api_error(StatusCode::CONFLICT, "MODEL_UNUSABLE", format!("{error:#}"));
    }
    let session_id = format!(
        "train-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    );
    let session = TrainingSession {
        preprocessing,
        model_id: request.model_id,
        card: request.card,
    };
    s.training_sessions
        .write()
        .await
        .insert(session_id.clone(), session);
    (
        StatusCode::CREATED,
        Json(serde_json::json!({"training_session_id": session_id})),
    )
        .into_response()
}

async fn train(State(s): State<AppState>, Path(session_id): Path<String>, body: Body) -> Response {
    let Some(session) = s.training_sessions.read().await.get(&session_id).cloned() else {
        return api_error(
            StatusCode::NOT_FOUND,
            "TRAINING_SESSION_NOT_FOUND",
            "Create a training session before sending batches.",
        );
    };
    let bytes = match to_bytes(body, MAX_BODY_BYTES).await {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "REQUEST_TOO_LARGE",
                format!("Cannot read the frames: {error}"),
            )
        }
    };
    let frames = match Frames::from_le_bytes(&bytes, &session.preprocessing) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "INVALID_TRAINING_INPUT",
                format!("{error:#}"),
            )
        }
    };

    if let Err(error) = model_store::model_id(&session.model_id) {
        return api_error(StatusCode::BAD_REQUEST, "INVALID_ID", format!("{error:#}"));
    }
    let claims = [
        Claim::Card(session.card),
        Claim::Model(session.model_id.clone()),
    ];
    let lease = match Lease::acquire(claims) {
        Ok(lease) => lease,
        Err(taken) => return claims::busy_response(taken),
    };
    blocking(move || {
        let _lease = lease;
        train_batch(&s, &session, &frames)
    })
    .await
}

/// Learn one batch and store the model. The caller holds the claims.
fn train_batch(s: &AppState, session: &TrainingSession, frames: &Frames) -> Response {
    let engine = match s.spectral_engines.on(session.card) {
        Ok(engine) => engine,
        Err(error) => return engine_failed(error),
    };
    let model = stored(s, &session.model_id).and_then(|model| match model {
        Some(model) => Ok(model),
        None => Ok(Model::new(&session.model_id, frames.bins())?),
    });
    let mut model = match model {
        Ok(model) => model,
        Err(error) => {
            return api_error(StatusCode::CONFLICT, "MODEL_UNUSABLE", format!("{error:#}"))
        }
    };
    if let Err(error) = pollster::block_on(engine.train(&mut model, frames)) {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "MODEL_TRAINING_FAILED",
            format!("Spectral training failed: {error:#}"),
        );
    }
    let mut bytes = Vec::new();
    if let Err(error) = model
        .save(&mut bytes)
        .map_err(anyhow::Error::from)
        .and_then(|()| keep(s, &session.model_id, &bytes))
    {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "MODEL_PERSISTENCE_FAILED",
            format!("Model persistence failed: {error:#}"),
        );
    }
    Json(serde_json::json!({
        "version": model.version(),
        "frames_learned": model.frames_learned(),
    }))
    .into_response()
}

fn write_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let mut cursor = std::io::Cursor::new(Vec::new());
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(&mut cursor, spec)?;
    for x in samples {
        writer.write_sample((x.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16)?;
    }
    writer.finalize()?;
    Ok(cursor.into_inner())
}

async fn generate(
    State(s): State<AppState>,
    payload: std::result::Result<Json<GenerateRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "INVALID_JSON",
                format!("Invalid JSON request body: {error}"),
            )
        }
    };

    if let Err(message) = cards::chosen(cards::detected(), &[req.card]) {
        return cards::invalid(message);
    }

    let model = match stored(&s, &req.model_id) {
        Ok(Some(model)) => model,
        Ok(None) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "MODEL_NOT_FOUND",
                "Train or import this model first.",
            )
        }
        Err(error) => {
            return api_error(StatusCode::CONFLICT, "MODEL_UNUSABLE", format!("{error:#}"))
        }
    };

    let seconds = req.seconds.unwrap_or(12.0).clamp(2.0, 600.0);
    let temperature = req.temperature.unwrap_or(0.8).clamp(0.1, 2.0);

    let lease = match Lease::acquire([Claim::Card(req.card)]) {
        Ok(lease) => lease,
        Err(taken) => return claims::busy_response(taken),
    };
    let cancel = CancelOnDrop(Arc::new(AtomicBool::new(false)));
    let cancelled = cancel.0.clone();
    blocking(move || {
        let _lease = lease;
        let engine = match s.spectral_engines.on(req.card) {
            Ok(engine) => engine,
            Err(error) => return engine_failed(error),
        };
        match pollster::block_on(engine.generate(&model, seconds, temperature, &cancelled)) {
            Ok(audio) => wav_response(&audio),
            Err(error) => api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "MODEL_GENERATION_FAILED",
                format!("Spectral generation failed: {error:#}"),
            ),
        }
    })
    .await
}

fn wav_response(audio: &[f32]) -> Response {
    match write_wav(audio, SAMPLE_RATE) {
        Ok(wav) => ([(header::CONTENT_TYPE, "audio/wav")], wav).into_response(),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "WAV_ENCODING_FAILED",
            format!("WAV encoding failed: {error:#}"),
        ),
    }
}

fn engine_failed(error: anyhow::Error) -> Response {
    api_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "GPU_INITIALIZATION_FAILED",
        format!("{error:#}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_dropped_request_cancels_its_work() {
        let guard = CancelOnDrop(Arc::default());
        let flag = guard.0.clone();
        assert!(!flag.load(Ordering::Relaxed));
        drop(guard);
        assert!(flag.load(Ordering::Relaxed));
    }

    #[test]
    fn a_second_batch_for_a_model_is_refused_at_once() {
        let _serial = claims::GPU_TESTS.lock().unwrap();
        let root = std::env::temp_dir().join(format!("spectral-busy-{}", std::process::id()));
        let state = AppState {
            jobs: crate::jobs::test_jobs(&root),
            spectral_engines: Arc::default(),
            dataset_dir: root.clone(),
            training_sessions: Arc::default(),
            dataset_lock: Arc::default(),
        };
        let session = TrainingSession {
            preprocessing: Preprocessing {
                sample_rate: 22050,
                fft_size: 256,
                hop_size: 64,
            },
            model_id: "busy".to_owned(),
            card: 1,
        };
        state
            .training_sessions
            .blocking_write()
            .insert("s".to_owned(), session);
        // Another batch writes the model on card 0; card 1 is free.
        let claims = [Claim::Card(0), Claim::Model("busy".to_owned())];
        let _other = Lease::acquire(claims).unwrap();
        let frames = Body::from(vec![0u8; 2 * 129 * 4]);
        let answer = tokio::runtime::Runtime::new().unwrap().block_on(train(
            State(state),
            Path("s".to_owned()),
            frames,
        ));
        assert_eq!(answer.status(), StatusCode::CONFLICT);
        let _ = std::fs::remove_dir_all(root);
    }
}
