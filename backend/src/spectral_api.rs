//! The Spectral model's generation route. It trains as a job, like the
//! Transformer.

use crate::{
    claims::{self, Claim, Lease},
    compute::{self, Backend},
    http::{api_error, ApiJson},
    jobs::new_id,
    model_store, songs, AppState,
};
use anyhow::Result;
use axum::{
    extract::State,
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
    Router,
};
use fahrstuhlmusik_song::spectral_wav;
use hmmly_ml_audio::spectral::Model;
use serde::Deserialize;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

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

/// The stored Spectral model `id`, or `None` if there is no model of that name.
fn stored(state: &AppState, id: &str) -> Result<Option<Model>> {
    model_store::read(state.jobs.artifacts().as_ref(), id)?
        .map(|bytes| Ok(Model::load(bytes.as_slice())?))
        .transpose()
}

#[derive(Deserialize)]
struct GenerateRequest {
    model_id: String,
    /// The card that generates.
    backend: Backend,
    card: u32,
    seconds: Option<f32>,
    temperature: Option<f32>,
}

pub(crate) fn routes() -> Router<AppState> {
    Router::new().route("/generate", post(generate))
}

async fn generate(State(s): State<AppState>, ApiJson(req): ApiJson<GenerateRequest>) -> Response {
    if let Err(message) = compute::chosen(compute::offers(), req.backend, &[req.card]) {
        return compute::invalid(message);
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

    let lease = match Lease::acquire([Claim::generating(req.backend, req.card)]) {
        Ok(lease) => lease,
        Err(taken) => return claims::busy_response(taken),
    };
    let cancel = CancelOnDrop(Arc::new(AtomicBool::new(false)));
    let cancelled = cancel.0.clone();
    blocking(move || {
        let _lease = lease;
        let engine = match s.spectral_engines.on(req.backend, req.card) {
            Ok(engine) => engine,
            Err(error) => return engine_failed(error),
        };
        match engine.generate(&model, seconds, temperature, &cancelled) {
            Ok(audio) => wav_response(audio, |wav| {
                // The answer holds the song whether or not it can be kept.
                if let Err(error) = songs::keep(&s.dataset_dir, &req.model_id, &new_id("song"), wav)
                {
                    eprintln!("Cannot keep the song: {error:#}");
                }
            }),
            Err(error) => api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "MODEL_GENERATION_FAILED",
                format!("Spectral generation failed: {error:#}"),
            ),
        }
    })
    .await
}

fn wav_response(audio: Vec<f32>, keep: impl FnOnce(&[u8])) -> Response {
    match spectral_wav(audio) {
        Ok(wav) => {
            keep(&wav);
            ([(header::CONTENT_TYPE, "audio/wav")], wav).into_response()
        }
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
}
