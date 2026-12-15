//! Versioned model artifacts and model-type dispatch.
//!
//! The spectral-statistics implementation remains the only executable model
//! type in this step. Full-song is deliberately reserved, not advertised as
//! trainable until its implementation is complete.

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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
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

impl Default for TrainingMetadata {
    fn default() -> Self {
        Self {
            sample_rate: None,
            fft_size: None,
            hop_size: None,
            dataset_description: None,
            parameters: BTreeMap::new(),
        }
    }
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
        let spectral = ModelImplementation {
            info: ModelTypeInfo {
                id: "spectral_analysis",
                display_name: "Spectral Analysis",
                available: true,
                training_supported: true,
                generation_supported: true,
                input_representation: "log-magnitude spectral frames",
                description: "Statistical spectral baseline using mean frequency-bin values and sampled adjacent-frame transitions.",
                preprocessing: Some(PreprocessingDefaults { sample_rate: 22050, fft_size: 1024, hop_size: 256, max_frequency: 4000 }),
            },
        };

        // Full-song is intentionally not registered as an executable model.
        Self {
            implementations: BTreeMap::from([(spectral.info.id, spectral)]),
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

    /// Full catalog includes reserved types so clients can explain why they
    /// cannot yet be selected. Only registered implementations resolve.
    pub fn list(&self) -> Vec<ModelTypeInfo> {
        let mut items: Vec<_> = self.implementations.values().map(|item| item.info).collect();
        items.push(ModelTypeInfo {
            id: "full_song",
            display_name: "Full-Song Model",
            available: false,
            training_supported: false,
            generation_supported: false,
            input_representation: "sequence-based audio representation (planned)",
            description: "Reserved for complete-song generation; implementation is not available yet.",
            preprocessing: None,
        });
        items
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
    fn reserved_full_song_type_is_not_reported_as_available() {
        let registry = ModelRegistry::default();
        assert!(registry.resolve(ModelType::FullSong).is_err());
        let types = registry.list();
        assert_eq!(types.len(), 2);
        let spectral = types.iter().find(|item| item.id == "spectral_analysis").unwrap();
        assert!(spectral.available && spectral.training_supported && spectral.generation_supported);
        let full_song = types.iter().find(|item| item.id == "full_song").unwrap();
        assert!(!full_song.available && !full_song.training_supported && !full_song.generation_supported);
    }
}
