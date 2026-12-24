//! Spectral training and generation routes. Frames arrive as raw
//! little-endian `f32`, one frame after the other.

use crate::{
    http::{api_error, require_token, MAX_BODY_BYTES},
    model_registry::ModelType,
    models_api::persist_model,
    spectral::Model,
    transformer::GpuLease,
    AppState,
};
use anyhow::Result;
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
    preprocessing: serde_json::Value,
}

#[derive(Clone, Serialize)]
pub(crate) struct TrainingSession {
    preprocessing: serde_json::Value,
    active_model_id: String,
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
    let runtime = match s.runtimes.resolve(ModelType::Spectral) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::NOT_IMPLEMENTED,
                "MODEL_RUNTIME_UNAVAILABLE",
                format!("{error:#}"),
            )
        }
    };
    if let Err(error) = runtime.validate_preprocessing(&request.preprocessing) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "INVALID_PREPROCESSING",
            format!("{error:#}"),
        );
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
        active_model_id: s.active_model_id.read().await.clone(),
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
    let active_id = s.active_model_id.read().await.clone();
    let Some(session) = s.training_sessions.read().await.get(&session_id).cloned() else {
        return api_error(
            StatusCode::NOT_FOUND,
            "TRAINING_SESSION_NOT_FOUND",
            "Create a training session before sending batches.",
        );
    };
    if session.active_model_id != active_id {
        return api_error(
            StatusCode::CONFLICT,
            "TRAINING_SESSION_MISMATCH",
            "The active model changed after this training session started.",
        );
    }
    let runtime = match s.runtimes.resolve(ModelType::Spectral) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::NOT_IMPLEMENTED,
                "MODEL_RUNTIME_UNAVAILABLE",
                format!("{error:#}"),
            )
        }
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
    let frames = match runtime.frames(&bytes, &session.preprocessing) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "INVALID_TRAINING_INPUT",
                format!("{error:#}"),
            )
        }
    };

    let mut model = s.model.write().await;
    let Some(_gpu) = GpuLease::acquire() else {
        return api_error(
            StatusCode::CONFLICT,
            "GPU_BUSY",
            "The GPU is busy with another job or check.",
        );
    };
    let mut trained: Model = model.clone();
    if let Err(error) = runtime.train(&s.gpu, &mut trained, &frames) {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "MODEL_TRAINING_FAILED",
            format!("Spectral training failed: {error:#}"),
        );
    }
    if let Err(error) = persist_model(&s, &trained).await {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "MODEL_PERSISTENCE_FAILED",
            format!("Model persistence failed: {error:#}"),
        );
    }
    *model = trained;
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

    let active_id = s.active_model_id.read().await.clone();
    let (model_type, model) = if req.model_id == active_id {
        (ModelType::Spectral, s.model.read().await.clone())
    } else {
        let artifact = match s.library.get(&req.model_id, &s.registry) {
            Ok(value) => value,
            Err(error) => {
                return api_error(
                    StatusCode::NOT_FOUND,
                    "MODEL_NOT_FOUND",
                    format!("{error:#}"),
                )
            }
        };
        match Model::from_weights(artifact.weights) {
            Ok(model) => (artifact.model_type, model),
            Err(error) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "INVALID_MODEL_WEIGHTS",
                    format!("{error:#}"),
                )
            }
        }
    };
    let runtime = match s.runtimes.resolve(model_type) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::NOT_IMPLEMENTED,
                "MODEL_RUNTIME_UNAVAILABLE",
                format!("{error:#}"),
            )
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
    let audio = match runtime.generate(&s.gpu, &model, seconds, temperature) {
        Ok(audio) => audio,
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "MODEL_GENERATION_FAILED",
                format!("Spectral generation failed: {error:#}"),
            )
        }
    };
    match write_wav(&audio, runtime.sample_rate()) {
        Ok(wav) => ([(header::CONTENT_TYPE, "audio/wav")], wav).into_response(),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "WAV_ENCODING_FAILED",
            format!("WAV encoding failed: {error:#}"),
        ),
    }
}
