//! Versioned model artifacts and model-type dispatch.
//!
//! Transformer is the primary trainable model. Its EnCodec token pipeline,
//! Safetensors artifacts, and PyTorch training worker are dispatched through
//! the dedicated neural workflow rather than the spectral frame runtime.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub const CURRENT_FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelType {
    SpectralAnalysis,
    FullSong,
}

impl ModelType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SpectralAnalysis => "spectral_analysis",
            Self::FullSong => "full_song",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TrainingMetadata {
    #[serde(default)]
    pub sample_rate: Option<u32>,
    #[serde(default)]
    pub fft_size: Option<u32>,
    #[serde(default)]
    pub hop_size: Option<u32>,
    #[serde(default)]
    pub dataset_description: Option<String>,
    /// Additional model-type-specific configuration. The selected model
    /// implementation is responsible for validating its own configuration.
    #[serde(default)]
    pub parameters: BTreeMap<String, Value>,
}


/// Portable, versioned model-file envelope. The weights field is intentionally
/// opaque at this layer: its schema is owned by the registered model type.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelArtifact {
    pub format_version: u32,
    pub model_id: String,
    #[serde(rename = "type")]
    pub model_type: ModelType,
    pub name: String,
    #[serde(default)]
    pub created_at: Option<String>,
    #[serde(default)]
    pub training: TrainingMetadata,
    pub weights: Value,
}

impl ModelArtifact {
    pub fn validate_envelope(&self) -> Result<(), String> {
        if self.format_version != CURRENT_FORMAT_VERSION {
            return Err(format!(
                "Unsupported model format version {} (supported: {}).",
                self.format_version, CURRENT_FORMAT_VERSION
            ));
        }
        if self.model_id.trim().is_empty() {
            return Err("Model ID must not be empty.".into());
        }
        if self.name.trim().is_empty() {
            return Err("Model name must not be empty.".into());
        }
        if !self.weights.is_object() {
            return Err("Model weights must be a JSON object.".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PreprocessingDefaults {
    pub sample_rate: u32,
    pub fft_size: u32,
    pub hop_size: u32,
    pub max_frequency: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModelTypeInfo {
    pub id: &'static str,
    pub display_name: &'static str,
    pub available: bool,
    pub training_supported: bool,
    pub generation_supported: bool,
    pub input_representation: &'static str,
    pub description: &'static str,
    pub preprocessing: Option<PreprocessingDefaults>,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelImplementation {
    pub info: ModelTypeInfo,
}

/// Small explicit registry. Implementations are added here only when their
/// preprocessing/training/generation paths are actually wired and supported.
#[derive(Clone)]
pub struct ModelRegistry {
    implementations: BTreeMap<&'static str, ModelImplementation>,
}

impl Default for ModelRegistry {
    fn default() -> Self {
        // The Transformer is a first-class trainable model. Its training and
        // Safetensors lifecycle are dispatched through the dedicated neural worker.
        let transformer = ModelImplementation {
            info: ModelTypeInfo {
                id: "full_song",
                display_name: "Full-Song Transformer",
                available: true,
                training_supported: true,
                generation_supported: false,
                input_representation: "EnCodec 48 kHz four-codebook frame tokens",
                description: "Causal frame Transformer trained with autoregressive next-frame prediction and persistent memory.",
                preprocessing: None,
            },
        };
            // Kept only for deserializing and validating stored JSON artifacts;
            // it is intentionally absent from the public model catalog.
            let legacy_spectral = ModelImplementation {
                info: ModelTypeInfo {
                    id: "spectral_analysis",
                    display_name: "Spectral Analysis",
                    available: false,
                    training_supported: false,
                    generation_supported: false,
                    input_representation: "legacy log-magnitude spectral frames",
                    description: "Not offered by the primary training workflow.",
                    preprocessing: None,
                },
            };
            Self {
                implementations: BTreeMap::from([
                    (transformer.info.id, transformer),
                    (legacy_spectral.info.id, legacy_spectral),
                ]),
            }
    }
}

impl ModelRegistry {
    pub fn resolve(&self, model_type: ModelType) -> Result<ModelImplementation, String> {
        self.implementations
            .get(model_type.as_str())
            .copied()
            .ok_or_else(|| format!(
                "Model type '{}' is recognized but is not implemented on this backend yet.",
                model_type.as_str()
            ))
    }

    /// Public model catalog. Transformer training is the primary supported
    /// workflow; legacy spectral dispatch remains internal and is not advertised.
    pub fn list(&self) -> Vec<ModelTypeInfo> {
        self.implementations.get("full_song").map(|item| vec![item.info]).unwrap_or_default()
    }

    pub fn validate_artifact(&self, artifact: &ModelArtifact) -> Result<(), String> {
        artifact.validate_envelope()?;
        self.resolve(artifact.model_type)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spectral_artifact() -> ModelArtifact {
        ModelArtifact {
            format_version: CURRENT_FORMAT_VERSION,
            model_id: "spectral-test-001".into(),
            model_type: ModelType::SpectralAnalysis,
            name: "Test Spectral Model".into(),
            created_at: None,
            training: TrainingMetadata::default(),
            weights: json!({"version": 0, "bins": 3, "mean": [0.0, 0.0, 0.0], "transitions": [], "frames_learned": 0}),
        }
    }

    #[test]
    fn spectral_artifact_round_trips_with_explicit_type() {
        let artifact = spectral_artifact();
        let encoded = serde_json::to_string(&artifact).unwrap();
        assert!(encoded.contains("\"type\":\"spectral_analysis\""));
        let decoded: ModelArtifact = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, artifact);
        ModelRegistry::default().validate_artifact(&decoded).unwrap();
    }

    #[test]
    fn unsupported_format_versions_are_rejected() {
        let mut artifact = spectral_artifact();
        artifact.format_version = CURRENT_FORMAT_VERSION + 1;
        assert!(artifact.validate_envelope().unwrap_err().contains("Unsupported model format"));
    }

    #[test]
    fn empty_identity_and_non_object_weights_are_rejected() {
        let mut artifact = spectral_artifact();
        artifact.model_id = "  ".into();
        assert!(artifact.validate_envelope().is_err());

        let mut artifact = spectral_artifact();
        artifact.weights = json!([]);
        assert!(artifact.validate_envelope().is_err());
    }

    #[test]
    fn transformer_is_the_primary_registered_trainable_model() {
        let registry = ModelRegistry::default();
        assert!(registry.resolve(ModelType::FullSong).is_ok());
        let types = registry.list();
        assert_eq!(types.len(), 1);
        let transformer = types.iter().find(|item| item.id == "full_song").unwrap();
        assert!(transformer.available && transformer.training_supported);
        assert!(!transformer.generation_supported);
        assert_eq!(transformer.input_representation, "EnCodec 48 kHz four-codebook frame tokens");
    }
}
