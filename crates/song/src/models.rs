//! What a model file says about itself, read the same way by the server and by
//! a browser that keeps models without one.
use anyhow::{anyhow, Context, Result};
use hmmly_ml_audio::{
    artifact::{self, ModelInfo, MusicTransformer},
    config::{GeneratorConfig, Precision, Shape},
    spectral::{Model, Preprocessing, SAMPLE_RATE as SPECTRAL_SAMPLE_RATE},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelType {
    Spectral,
    Transformer,
}

#[derive(Debug, Serialize)]
pub struct Info {
    pub model_id: String,
    #[serde(rename = "type")]
    pub model_type: ModelType,
    pub parameter_count: u64,
    pub trained: bool,
    pub training: Value,
}

/// A model before any training.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum NewModel {
    Transformer { shape: Shape, seed: u64 },
    Spectral { preprocessing: Preprocessing },
}

/// The file of a new model of either type, made the same way by the server and
/// by a browser without one.
///
/// # Errors
///
/// The name or the sizes cannot make a model.
/// What the processor computes a Transformer in; a Spectral model's weights
/// are always kept in it.
pub const CPU_PRECISION: Precision = Precision::Float32;

pub fn new_file(name: &str, model: &NewModel, precision: Precision) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    match model {
        NewModel::Transformer { shape, seed } => {
            let config = GeneratorConfig::new(*shape, precision);
            MusicTransformer::initialize(name, config, *seed)?.save(&mut bytes)?;
        }
        NewModel::Spectral { preprocessing } => {
            Model::new(name, preprocessing.bins()?)?.save(&mut bytes)?;
        }
    }
    Ok(bytes)
}

/// The one rule for model and job IDs, which become file names and artifact ids.
#[must_use]
pub fn safe_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 95
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Check a model file of any type completely and describe it.
///
/// # Errors
///
/// The file is not a model, or the name in it cannot be one.
pub fn describe(bytes: &[u8]) -> Result<Info> {
    let info = match artifact::inspect(bytes).context("Not a model file of a known type.")? {
        ModelInfo::Transformer {
            model_id,
            config,
            parameter_count,
            trained,
        } => Info {
            model_id,
            model_type: ModelType::Transformer,
            parameter_count,
            trained,
            training: json!(config),
        },
        ModelInfo::Spectral {
            model_id,
            bins,
            frames_learned,
            parameter_count,
            trained,
            ..
        } => Info {
            model_id,
            model_type: ModelType::Spectral,
            parameter_count,
            trained,
            training: json!({
                "sample_rate": SPECTRAL_SAMPLE_RATE, "frames": frames_learned,
                // A frame holds half a window's frequencies and the constant one.
                "fft_size": bins.saturating_sub(1).saturating_mul(2),
            }),
        },
    };
    // The name inside the file becomes its id.
    if !safe_id(&info.model_id) {
        return Err(anyhow!(
            "A name may hold ASCII letters, digits, '-' and '_', at most 95 characters."
        ));
    }
    Ok(info)
}
