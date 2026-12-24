//! Spectral training and generation routes. Frames arrive as raw
//! little-endian `f32`, one frame after the other.

use crate::{
    http::{api_error, require_token, MAX_BODY_BYTES},
    model_store, neural_artifact,
    spectral::{Model, SpectralRuntime, SAMPLE_RATE},
    transformer::GpuLease,
    AppState,
};
use anyhow::{anyhow, Result};
use axum::{
    body::{to_bytes, Body},
    extract::{rejection::JsonRejection, Path, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
    Json, Router,
};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct CreateTrainingSessionRequest {
    model_id: String,
    preprocessing: serde_json::Value,
}

#[derive(Clone, Serialize)]
pub(crate) struct TrainingSession {
    preprocessing: serde_json::Value,
    model_id: String,
}

/// The stored Spectral model `id`, or `None` if there is no model of that name.
fn stored(state: &AppState, id: &str) -> Result<Option<Model>> {
    if !neural_artifact::safe_id(id) {
        return Err(anyhow!(
            "A model name may hold ASCII letters, digits, '-' and '_', at most 96 characters."
        ));
    }
    match std::fs::read(model_store::file(&state.dataset_dir, id)) {
        Ok(bytes) => Ok(Some(Model::load(&bytes)?.1)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

#[derive(Deserialize)]
struct GenerateRequest {
    model_id: String,
    seconds: Option<f32>,
    temperature: Option<f32>,
}

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/training-sessions", post(create_training_session))
        .route("/training-sessions/:session_id/frames", post(train))
        .route("/generate", post(generate))
}

async fn create_training_session(
    State(s): State<AppState>,
    headers: HeaderMap,
    payload: std::result::Result<Json<CreateTrainingSessionRequest>, JsonRejection>,
) -> Response {
    require_token!(s, headers);
    let Json(request) = match payload {
        Ok(value) => value,
        Err(error) => {
            return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", format!("{error}"))
        }
    };
    if let Err(error) = SpectralRuntime.validate_preprocessing(&request.preprocessing) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_PREPROCESSING",
            format!("{error:#}"),
        );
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
        preprocessing: request.preprocessing,
        model_id: request.model_id,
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

async fn train(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path(session_id): Path<String>,
    body: Body,
) -> Response {
    require_token!(s, headers);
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
    let frames = match SpectralRuntime.frames(&bytes, &session.preprocessing) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "INVALID_TRAINING_INPUT",
                format!("{error:#}"),
            )
        }
    };

    // The lease also keeps two batches from writing the model at once.
    let Some(_gpu) = GpuLease::acquire() else {
        return api_error(
            StatusCode::CONFLICT,
            "GPU_BUSY",
            "The GPU is busy with another job or check.",
        );
    };
    let mut model = match stored(&s, &session.model_id) {
        Ok(model) => model.unwrap_or_default(),
        Err(error) => {
            return api_error(StatusCode::CONFLICT, "MODEL_UNUSABLE", format!("{error:#}"))
        }
    };
    if let Err(error) = SpectralRuntime.train(&s.gpu, &mut model, &frames) {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "MODEL_TRAINING_FAILED",
            format!("Spectral training failed: {error:#}"),
        );
    }
    if let Err(error) = model
        .save(&session.model_id)
        .and_then(|bytes| model_store::write(&s.dataset_dir, &session.model_id, &bytes))
    {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "MODEL_PERSISTENCE_FAILED",
            format!("Model persistence failed: {error:#}"),
        );
    }
    Json(serde_json::json!({
        "version": model.version,
        "frames_learned": model.frames_learned,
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
    headers: HeaderMap,
    payload: std::result::Result<Json<GenerateRequest>, JsonRejection>,
) -> Response {
    require_token!(s, headers);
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

    let Some(_gpu) = GpuLease::acquire() else {
        return api_error(
            StatusCode::CONFLICT,
            "GPU_BUSY",
            "The GPU is busy with another job or check.",
        );
    };
    let audio = match SpectralRuntime.generate(&s.gpu, &model, seconds, temperature) {
        Ok(audio) => audio,
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "MODEL_GENERATION_FAILED",
                format!("Spectral generation failed: {error:#}"),
            )
        }
    };
    match write_wav(&audio, SAMPLE_RATE) {
        Ok(wav) => ([(header::CONTENT_TYPE, "audio/wav")], wav).into_response(),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "WAV_ENCODING_FAILED",
            format!("WAV encoding failed: {error:#}"),
        ),
    }
}
