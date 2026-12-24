//! The Spectral model: its weights, preprocessing and runtime.
use crate::spectral_gpu::GpuEngine;
use anyhow::{anyhow, Result};
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Names a Spectral model file's manifest in its Safetensors metadata.
pub(crate) const MANIFEST_KEY: &str = "fahrstuhl_spectral";
pub(crate) const SAMPLE_RATE: u32 = 22050;

#[derive(Serialize, Deserialize)]
struct Manifest {
    model_id: String,
    version: u64,
    bins: usize,
    frames_learned: usize,
}

#[derive(Clone)]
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
}
impl PreprocessingConfig {
    fn validate(&self) -> Result<()> {
        // The current spectral synthesis kernel emits 22.05 kHz audio and
        // derives its hop from NFFT/4. Reject configurations it cannot honor.
        if self.sample_rate != SAMPLE_RATE
            || !(256..=4096).contains(&self.fft_size)
            || !self.fft_size.is_power_of_two()
            || self.hop_size != self.fft_size / 4
        {
            return Err(anyhow!("Unsupported spectral preprocessing configuration. This backend currently requires 22050 Hz, a power-of-two FFT size from 256 to 4096, and hop size equal to FFT size / 4."));
        }
        Ok(())
    }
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

/// Preprocessing, training and generation of the Spectral model.
pub(crate) struct SpectralRuntime;

impl SpectralRuntime {
    pub(crate) fn validate_preprocessing(&self, config: &serde_json::Value) -> Result<()> {
        let config: PreprocessingConfig = serde_json::from_value(config.clone())?;
        config.validate()
    }

    pub(crate) fn frames(&self, bytes: &[u8], config: &serde_json::Value) -> Result<Frames> {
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

    pub(crate) fn train(&self, gpu: &GpuEngine, model: &mut Model, frames: &Frames) -> Result<()> {
        if model.bins != frames.bins {
            *model = Model {
                bins: frames.bins,
                mean: vec![0.0; frames.bins],
                ..Model::default()
            };
        }
        gpu.train(model, frames)
    }

    pub(crate) fn generate(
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

fn bytes_of(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_le_bytes).collect()
}

fn floats(tensors: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let tensor = tensors.tensor(name)?;
    if tensor.dtype() != Dtype::F32 {
        return Err(anyhow!("Spectral model weights must be f32."));
    }
    let (values, _) = tensor.data().as_chunks::<4>();
    Ok(values.iter().map(|v| f32::from_le_bytes(*v)).collect())
}

impl Model {
    pub(crate) fn parameter_count(&self) -> u64 {
        ((self.transitions.len() + 1) * self.bins) as u64
    }

    /// The model file of this model under the name `model_id`.
    pub(crate) fn save(&self, model_id: &str) -> Result<Vec<u8>> {
        let manifest = Manifest {
            model_id: model_id.to_owned(),
            version: self.version,
            bins: self.bins,
            frames_learned: self.frames_learned,
        };
        let metadata =
            HashMap::from([(MANIFEST_KEY.to_owned(), serde_json::to_string(&manifest)?)]);
        let mean = bytes_of(self.mean.iter().copied());
        let transitions = bytes_of(self.transitions.iter().flatten().copied());
        let tensors = [
            ("mean", TensorView::new(Dtype::F32, vec![self.bins], &mean)?),
            (
                "transitions",
                TensorView::new(
                    Dtype::F32,
                    vec![self.transitions.len(), self.bins],
                    &transitions,
                )?,
            ),
        ];
        Ok(safetensors::serialize(tensors, Some(metadata))?)
    }

    /// A model file's name and model.
    pub(crate) fn load(bytes: &[u8]) -> Result<(String, Self)> {
        let (_, header) = SafeTensors::read_metadata(bytes)?;
        let manifest = header
            .metadata()
            .as_ref()
            .and_then(|values| values.get(MANIFEST_KEY))
            .ok_or_else(|| anyhow!("Not a Spectral model."))?;
        let manifest: Manifest = serde_json::from_str(manifest)?;
        if !(2..=2049).contains(&manifest.bins) {
            return Err(anyhow!("Invalid Spectral model weights."));
        }
        let tensors = SafeTensors::deserialize(bytes)?;
        let model = Self {
            version: manifest.version,
            bins: manifest.bins,
            mean: floats(&tensors, "mean")?,
            transitions: floats(&tensors, "transitions")?
                .chunks(manifest.bins)
                .map(<[f32]>::to_vec)
                .collect(),
            frames_learned: manifest.frames_learned,
        };
        if !valid_spectral_model(&model) {
            return Err(anyhow!("Invalid Spectral model weights."));
        }
        Ok((manifest.model_id, model))
    }
}

fn valid_spectral_model(model: &Model) -> bool {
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
    fn a_model_file_keeps_its_name_and_weights() {
        let model = Model {
            version: 2,
            bins: 3,
            mean: vec![0.0, 0.1, 0.2],
            transitions: vec![vec![1.0, 2.0, 3.0]],
            frames_learned: 5,
        };
        let (id, loaded) = Model::load(&model.save("name").unwrap()).unwrap();
        assert_eq!((id.as_str(), loaded.version), ("name", 2));
        assert_eq!(
            (loaded.mean, loaded.transitions),
            (model.mean, model.transitions)
        );
        assert!(Model::load(b"unexpected").is_err());
    }

    #[test]
    fn frames_must_match_the_preprocessing() {
        let runtime = SpectralRuntime;
        let preprocessing = json!({
            "sample_rate": 22050, "fft_size": 256, "hop_size": 64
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
}
