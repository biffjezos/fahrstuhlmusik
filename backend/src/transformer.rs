//! What the server's machine can compute, and whether a Transformer fits it.
use crate::{
    capabilities::{self, Work},
    claims,
    compute::{self, Backend},
    http::{api_error, invalid_id, ApiJson},
    model_store, AppState,
};
use anyhow::Result;
use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use hmmly_ml_audio::{
    config::{GeneratorConfig, Shape},
    memory,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/capabilities", get(capabilities_report))
        .route("/compute/shared", post(shared_device))
        .route("/models/transformer/fit", post(fit))
}

#[derive(Deserialize)]
struct Choice {
    backend: Backend,
    cards: Vec<u32>,
}

#[derive(Deserialize)]
struct Pair {
    one: Choice,
    other: Choice,
}

/// Whether two steps, as chosen on a page, would meet on one device here.
async fn shared_device(ApiJson(Pair { one, other }): ApiJson<Pair>) -> Response {
    // Only cards this machine has: each list is then as short as its cards.
    for choice in [&one, &other] {
        if let Err(message) = compute::chosen(compute::offers(), choice.backend, &choice.cards) {
            return compute::invalid(message);
        }
    }
    let shared = claims::share_device((one.backend, &one.cards), (other.backend, &other.cards));
    Json(serde_json::json!({ "shared": shared })).into_response()
}

async fn capabilities_report() -> Response {
    match tokio::task::spawn_blocking(capabilities::report).await {
        Ok(report) => Json(report).into_response(),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "CAPABILITIES_FAILED",
            format!("{error:#}"),
        ),
    }
}

#[derive(Deserialize)]
struct FitRequest {
    model_id: String,
    /// The size of the model to be created, if none of that name exists.
    shape: Option<Shape>,
    work: Work,
    backend: Backend,
    cards: Vec<u32>,
}

/// How large a model is and what it takes, as estimates.
#[derive(Serialize)]
struct ModelSize {
    parameter_count: u64,
    training_bytes: u64,
    generation_bytes: u64,
    codec_frame_rate: u32,
    chunk_frames: usize,
    context_frames: usize,
    training_sequence_frames: usize,
    chunk_seconds: f64,
    context_seconds: f64,
}

fn size_of(config: &GeneratorConfig) -> Result<ModelSize> {
    Ok(ModelSize {
        parameter_count: config.parameter_count()?,
        training_bytes: memory::training_bytes(config)?,
        generation_bytes: memory::generation_bytes(config)?,
        codec_frame_rate: config.code_frame_rate,
        chunk_frames: config.chunk_frames,
        context_frames: config.context_frames,
        training_sequence_frames: config
            .memory_tokens
            .checked_add(config.context_frames)
            .ok_or_else(|| anyhow::anyhow!("Training sequence length overflow."))?,
        chunk_seconds: config.chunk_frames as f64 / f64::from(config.code_frame_rate),
        context_seconds: config.context_frames as f64 / f64::from(config.code_frame_rate),
    })
}

/// The size of a model, and why the chosen cards cannot hold it, before
/// anything is started.
async fn fit(State(s): State<AppState>, ApiJson(request): ApiJson<FitRequest>) -> Response {
    if model_store::model_id(&request.model_id).is_err() {
        return invalid_id();
    }
    let chosen = match compute::chosen(compute::offers(), request.backend, &request.cards) {
        Ok(chosen) => chosen,
        Err(message) => return compute::invalid(message),
    };
    let store = s.jobs.artifacts();
    let checked = tokio::task::spawn_blocking(move || {
        let config = match model_store::read(store.as_ref(), &request.model_id)? {
            Some(weights) => model_store::transformer(&weights)?.1,
            None => {
                let Some(shape) = request.shape else {
                    return Ok((None, None));
                };
                let precision = compute::new_model_precision(
                    compute::offers(),
                    request.backend,
                    &request.cards,
                )?;
                GeneratorConfig::new(shape, precision)
            }
        };
        let size = size_of(&config)?;
        let warning = capabilities::check_fits_all(&chosen, &config, request.work)
            .err()
            .map(|error| format!("{error:#}"));
        Ok::<_, anyhow::Error>((Some(size), warning))
    })
    .await;
    match checked {
        Ok(checked) => {
            // A size the model cannot have is said like one that does not fit.
            let (size, warning) =
                checked.unwrap_or_else(|error| (None, Some(format!("{error:#}"))));
            Json(json!({ "warning": warning, "size": size })).into_response()
        }
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "FIT_TASK_FAILED",
            format!("{error:#}"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_fit_answer_names_the_size_the_page_reads() {
        let config = crate::capabilities::example_config();
        let size = serde_json::to_value(size_of(&config).unwrap()).unwrap();
        assert_eq!(
            size["parameter_count"],
            json!(config.parameter_count().unwrap())
        );
        let generate = size["generation_bytes"].as_u64().unwrap();
        assert!(size["training_bytes"].as_u64().unwrap() > generate && generate > 0);
        assert_eq!(
            size["codec_frame_rate"],
            json!(hmmly_ml_audio::config::FRAME_RATE)
        );
        assert_eq!(size["chunk_frames"], json!(config.chunk_frames));
        assert_eq!(
            size["training_sequence_frames"],
            json!(config.memory_tokens + config.context_frames)
        );
    }
}
