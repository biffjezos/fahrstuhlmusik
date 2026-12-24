//! The Spectral model: its weights, preprocessing and runtime.
use crate::{model_registry::ModelType, spectral_gpu::GpuEngine};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, sync::Arc};

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Model {
    pub(crate) version: u64,
    pub(crate) bins: usize,
    pub(crate) mean: Vec<f32>,
    pub(crate) transitions: Vec<Vec<f32>>,
    pub(crate) frames_learned: usize,
}

impl Default for Model {
    fn default() -> Self {
        Self {
            version: 0,
            bins: 513,
            mean: vec![0.0; 513],
            transitions: Vec::new(),
            frames_learned: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct PreprocessingConfig {
    sample_rate: u32,
    fft_size: u32,
    hop_size: u32,
    max_frequency: u32,
}
impl PreprocessingConfig {
    fn validate(&self) -> Result<()> {
        // The current spectral synthesis kernel emits 22.05 kHz audio and
        // derives its hop from NFFT/4. Reject configurations it cannot honor.
        if self.sample_rate != 22050
            || !(256..=4096).contains(&self.fft_size)
            || !self.fft_size.is_power_of_two()
            || self.hop_size != self.fft_size / 4
            || self.max_frequency == 0
            || self.max_frequency > self.sample_rate / 2
        {
            return Err(anyhow!("Unsupported spectral preprocessing configuration. This backend currently requires 22050 Hz, a power-of-two FFT size from 256 to 4096, hop size equal to FFT size / 4, and max frequency no higher than Nyquist."));
        }
        Ok(())
    }
}

/// Model-specific execution contract. Each model family owns its weight schema,
/// validation, training and generation implementation; HTTP handlers only
/// dispatch through this interface. New model families can be added without
/// adding model-specific branches to the request handlers.
pub(crate) trait ModelRuntime: Send + Sync {
    fn model_type(&self) -> ModelType;
    fn sample_rate(&self) -> u32;
    fn validate_weights(&self, weights: &serde_json::Value) -> Result<()>;
    fn validate_preprocessing(&self, config: &serde_json::Value) -> Result<()>;
    /// The frames of a request: finite values, one frame after the other.
    fn frames(&self, bytes: &[u8], config: &serde_json::Value) -> Result<Frames>;
    fn train(&self, gpu: &GpuEngine, model: &mut Model, frames: &Frames) -> Result<()>;
    fn generate(
        &self,
        gpu: &GpuEngine,
        model: &Model,
        seconds: f32,
        temperature: f32,
    ) -> Result<Vec<f32>>;
}

/// Spectral frames of `bins` values each.
pub(crate) struct Frames {
    pub(crate) bins: usize,
    pub(crate) values: Vec<f32>,
}

impl Frames {
    pub(crate) fn count(&self) -> usize {
        self.values.len() / self.bins
    }
}

pub(crate) struct SpectralRuntime;

impl ModelRuntime for SpectralRuntime {
    fn model_type(&self) -> ModelType {
        ModelType::Spectral
    }
    fn sample_rate(&self) -> u32 {
        22050
    }

    fn validate_weights(&self, weights: &serde_json::Value) -> Result<()> {
        Model::from_weights(weights.clone()).map(|_| ())
    }

    fn validate_preprocessing(&self, config: &serde_json::Value) -> Result<()> {
        let config: PreprocessingConfig = serde_json::from_value(config.clone())?;
        config.validate()
    }

    fn frames(&self, bytes: &[u8], config: &serde_json::Value) -> Result<Frames> {
        let config: PreprocessingConfig = serde_json::from_value(config.clone())?;
        config.validate()?;
        let bins = config.fft_size as usize / 2 + 1;
        let (values, rest) = bytes.as_chunks::<4>();
        if !rest.is_empty() || values.len() % bins != 0 {
            return Err(anyhow!(
                "The request does not hold whole frames of {bins} values."
            ));
        }
        let values: Vec<f32> = values.iter().map(|v| f32::from_le_bytes(*v)).collect();
        if !(2..=50000).contains(&(values.len() / bins)) {
            return Err(anyhow!("Expected 2..50000 spectral frames."));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(anyhow!("Spectral frames must be finite numbers."));
        }
        Ok(Frames { bins, values })
    }

    fn train(&self, gpu: &GpuEngine, model: &mut Model, frames: &Frames) -> Result<()> {
        if model.bins != frames.bins {
            *model = Model {
                bins: frames.bins,
                mean: vec![0.0; frames.bins],
                ..Model::default()
            };
        }
        gpu.train(model, frames)
    }

    fn generate(
        &self,
        gpu: &GpuEngine,
        model: &Model,
        seconds: f32,
        temperature: f32,
    ) -> Result<Vec<f32>> {
        if model.frames_learned == 0 {
            return Err(anyhow!("Train the model before generating audio."));
        }
        gpu.generate(model, seconds, temperature)
    }
}

#[derive(Clone)]
pub(crate) struct ModelRuntimeRegistry {
    runtimes: HashMap<ModelType, Arc<dyn ModelRuntime>>,
}

impl Default for ModelRuntimeRegistry {
    fn default() -> Self {
        let spectral: Arc<dyn ModelRuntime> = Arc::new(SpectralRuntime);
        Self {
            runtimes: HashMap::from([(spectral.model_type(), spectral)]),
        }
    }
}

impl ModelRuntimeRegistry {
    pub(crate) fn resolve(&self, model_type: ModelType) -> Result<Arc<dyn ModelRuntime>> {
        self.runtimes.get(&model_type).cloned().ok_or_else(|| {
            anyhow!(
                "Model type '{}' has no registered execution runtime.",
                model_type.as_str()
            )
        })
    }

    #[cfg(test)]
    fn supports(&self, model_type: ModelType) -> bool {
        self.runtimes.contains_key(&model_type)
    }
}

impl Model {
    /// The model in the `weights` of a model file.
    pub(crate) fn from_weights(weights: serde_json::Value) -> Result<Self> {
        let model: Self = serde_json::from_value(weights)?;
        if !valid_spectral_model(&model) {
            return Err(anyhow!("Invalid Spectral model weights."));
        }
        Ok(model)
    }
}

pub(crate) fn valid_spectral_model(model: &Model) -> bool {
    model.bins >= 2
        && model.bins <= 2049
        && model.mean.len() == model.bins
        && model.transitions.len() <= 8192
        && model.mean.iter().all(|v| v.is_finite())
        && model
            .transitions
            .iter()
            .all(|row| row.len() == model.bins && row.iter().all(|v| v.is_finite()))
}

#[cfg(test)]
mod model_runtime_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn runtime_registry_exposes_every_executable_model_type() {
        let runtimes = ModelRuntimeRegistry::default();
        assert!(runtimes.supports(ModelType::Spectral));
        assert!(!runtimes.supports(ModelType::Transformer));
        assert_eq!(
            runtimes.resolve(ModelType::Spectral).unwrap().sample_rate(),
            22050
        );
        assert!(runtimes.resolve(ModelType::Transformer).is_err());
    }

    #[test]
    fn spectral_runtime_validates_opaque_weight_payloads() {
        let runtime = SpectralRuntime;
        let valid = json!({
            "version": 0, "bins": 3, "mean": [0.0, 0.1, 0.2],
            "transitions": [], "frames_learned": 0
        });
        assert!(runtime.validate_weights(&valid).is_ok());
        assert!(runtime
            .validate_weights(&json!({"unexpected": true}))
            .is_err());

        let preprocessing = json!({
            "sample_rate": 22050, "fft_size": 256, "hop_size": 64, "max_frequency": 4000
        });
        assert!(runtime.validate_preprocessing(&preprocessing).is_ok());
        let bytes =
            |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let frames = runtime.frames(&bytes(&[0.5; 258]), &preprocessing).unwrap();
        assert_eq!((frames.bins, frames.count()), (129, 2));
        assert!(runtime.frames(&bytes(&[0.0; 256]), &preprocessing).is_err());
        assert!(runtime
            .frames(&bytes(&[f32::NAN; 258]), &preprocessing)
            .is_err());
    }
}

#[cfg(test)]
mod preprocessing_config_tests {
    use super::PreprocessingConfig;

    fn config() -> PreprocessingConfig {
        PreprocessingConfig {
            sample_rate: 22050,
            fft_size: 1024,
            hop_size: 256,
            max_frequency: 4000,
        }
    }

    #[test]
    fn accepts_supported_spectral_preprocessing() {
        assert!(config().validate().is_ok());
    }

    #[test]
    fn rejects_sample_rates_the_synthesis_kernel_cannot_emit() {
        let mut value = config();
        value.sample_rate = 44100;
        assert!(value.validate().is_err());
    }

    #[test]
    fn rejects_non_power_of_two_fft_sizes() {
        let mut value = config();
        value.fft_size = 1000;
        value.hop_size = 250;
        assert!(value.validate().is_err());
    }

    #[test]
    fn rejects_hop_sizes_not_supported_by_the_kernel() {
        let mut value = config();
        value.hop_size = 512;
        assert!(value.validate().is_err());
    }

    #[test]
    fn rejects_frequency_limits_above_nyquist() {
        let mut value = config();
        value.max_frequency = 11026;
        assert!(value.validate().is_err());
    }
}
