//! Versioned, device-independent architecture contract for the Transformer generator.
//! Training and generation on this contract come from hmmly-ml.
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};

pub use hmmly_ml_audio::config::ARCHITECTURE_ID;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    Float32,
    Float16,
    BFloat16,
}

impl Precision {
    pub fn bytes_per_parameter(self) -> u64 {
        match self {
            Self::Float32 => 4,
            Self::Float16 | Self::BFloat16 => 2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GeneratorConfig {
    pub architecture_id: String,
    pub codec_id: String,
    pub codec_format_version: u32,
    pub sample_rate: u32,
    pub codebook_count: u32,
    pub codebook_size: u32,
    pub code_frame_rate: u32,
    pub layers: u32,
    pub hidden_size: u32,
    pub attention_heads: u32,
    pub feed_forward_size: u32,
    pub context_frames: u32,
    pub chunk_frames: u32,
    pub memory_tokens: u32,
    pub precision: Precision,
}

impl Default for GeneratorConfig {
    fn default() -> Self {
        Self {
            architecture_id: ARCHITECTURE_ID.to_owned(),
            codec_id: "facebook/encodec_48khz".to_owned(),
            codec_format_version: 1,
            sample_rate: 48_000,
            codebook_count: 4,
            codebook_size: 1_024,
            code_frame_rate: 150,
            layers: 12,
            hidden_size: 768,
            attention_heads: 12,
            feed_forward_size: 3_072,
            context_frames: 4_500,
            chunk_frames: 300,
            memory_tokens: 256,
            precision: Precision::Float32,
        }
    }
}

/// Model sizes offered to the user, smallest first.
pub const PRESETS: [&str; 3] = ["tiny", "small", "base"];

impl GeneratorConfig {
    pub fn preset(id: &str) -> Result<Self> {
        let sized = |layers, hidden_size, attention_heads, context_frames, memory_tokens| Self {
            layers,
            hidden_size,
            attention_heads,
            context_frames,
            memory_tokens,
            feed_forward_size: hidden_size * 4,
            ..Self::default()
        };
        match id {
            "tiny" => Ok(sized(4, 256, 4, 900, 32)),
            "small" => Ok(sized(8, 512, 8, 2_250, 128)),
            "base" => Ok(Self::default()),
            _ => Err(anyhow!(
                "Unknown model size '{id}'. Choose one of {PRESETS:?}."
            )),
        }
    }

    fn sequence_length(&self) -> u64 {
        u64::from(self.context_frames) + u64::from(self.memory_tokens)
    }

    /// Attention workspace for the worst case of a full score matrix.
    fn attention_bytes(&self) -> u64 {
        self.sequence_length().pow(2) * u64::from(self.attention_heads) * 4
    }

    /// Estimated GPU memory for one training step with activation recomputation:
    /// weights, gradient and two optimizer moments, activations, attention and
    /// a fixed allowance for the CUDA runtime.
    pub fn training_memory_bytes(&self) -> Result<u64> {
        let weights = self.weight_bytes()?;
        let (tokens, d, f) = (
            self.sequence_length(),
            u64::from(self.hidden_size),
            u64::from(self.feed_forward_size),
        );
        let activations =
            tokens * (6 * d + 3 * f) * 4 * 2 + u64::from(self.layers) * tokens * d * 4;
        Ok(weights * 4 + activations + self.attention_bytes() * 2 + 1_200_000_000)
    }

    /// Estimated GPU memory for generation, including the EnCodec decoder.
    pub fn generation_memory_bytes(&self) -> Result<u64> {
        Ok(self.weight_bytes()? + self.kv_cache_bytes(1)? + self.attention_bytes() + 800_000_000)
    }

    pub fn validate(&self) -> Result<()> {
        if self.architecture_id != ARCHITECTURE_ID
            || self.codec_id != "facebook/encodec_48khz"
            || self.codec_format_version != 1
            || self.sample_rate != 48_000
            || self.codebook_count != 4
            || self.codebook_size != 1_024
            || self.code_frame_rate != 150
        {
            return Err(anyhow!("Generator configuration is incompatible with EnCodec 48 kHz stereo 6 kbps token format v1."));
        }
        if !(2..=48).contains(&self.layers)
            || !(128..=4_096).contains(&self.hidden_size)
            || self.attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.attention_heads)
            || !(self.hidden_size / self.attention_heads).is_multiple_of(2)
            || self.feed_forward_size < self.hidden_size
            || self.feed_forward_size > self.hidden_size.saturating_mul(8)
        {
            return Err(anyhow!("Invalid transformer dimensions."));
        }
        if self.chunk_frames == 0
            || self.context_frames < self.chunk_frames
            || self.context_frames > 150 * 120
            || self.memory_tokens == 0
            || self.memory_tokens > 4_096
        {
            return Err(anyhow!(
                "Invalid long-form context, chunk, or memory configuration."
            ));
        }
        Ok(())
    }

    /// Parameters for codebook embeddings/heads and transformer blocks.
    /// Each block uses Q/K/V/O projections, a SwiGLU FFN, and two RMSNorms.
    pub fn parameter_count(&self) -> Result<u64> {
        self.validate()?;
        let d = u64::from(self.hidden_size);
        let f = u64::from(self.feed_forward_size);
        let books = u64::from(self.codebook_count);
        let vocab = u64::from(self.codebook_size);
        let layers = u64::from(self.layers);
        let embeddings_and_heads = 2 * books * vocab * d;
        let transformer_block = 4 * d * d + 3 * d * f + 2 * d;
        let memory_bank = u64::from(self.memory_tokens) * d;
        let memory_update_block = transformer_block;
        embeddings_and_heads
            .checked_add(
                layers
                    .checked_mul(transformer_block)
                    .ok_or_else(|| anyhow!("Parameter count overflow."))?,
            )
            .and_then(|value| value.checked_add(memory_bank))
            .and_then(|value| value.checked_add(memory_update_block))
            .ok_or_else(|| anyhow!("Parameter count overflow."))
    }

    pub fn weight_bytes(&self) -> Result<u64> {
        self.parameter_count()?
            .checked_mul(self.precision.bytes_per_parameter())
            .ok_or_else(|| anyhow!("Model weight size overflow."))
    }

    /// Approximate single-sample self-attention K/V cache; excludes activations,
    /// optimizer states, allocator overhead, and the memory updater workspace.
    pub fn kv_cache_bytes(&self, batch_size: u32) -> Result<u64> {
        self.validate()?;
        let sequence = u64::from(self.context_frames) + u64::from(self.memory_tokens);
        u64::from(self.layers)
            .checked_mul(2)
            .and_then(|value| value.checked_mul(sequence))
            .and_then(|value| value.checked_mul(u64::from(self.hidden_size)))
            .and_then(|value| value.checked_mul(u64::from(batch_size)))
            .and_then(|value| value.checked_mul(self.precision.bytes_per_parameter()))
            .ok_or_else(|| anyhow!("Attention cache size overflow."))
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ArchitectureReport {
    pub architecture_id: &'static str,
    pub family: &'static str,
    pub token_layout: &'static str,
    pub temporal_model: &'static str,
    pub long_form_strategy: &'static str,
    pub conditioning: &'static str,
    pub prediction: &'static str,
    pub config: GeneratorConfig,
    pub parameter_count: u64,
    pub estimated_weight_bytes: u64,
    pub estimated_kv_cache_bytes_batch_1: u64,
    pub caveats: Vec<&'static str>,
}

pub fn architecture_report() -> Result<ArchitectureReport> {
    let config = GeneratorConfig::default();
    let parameter_count = config.parameter_count()?;
    let estimated_weight_bytes = config.weight_bytes()?;
    let estimated_kv_cache_bytes_batch_1 = config.kv_cache_bytes(1)?;
    Ok(ArchitectureReport {
        architecture_id: ARCHITECTURE_ID,
        family: "causal decoder-only frame Transformer",
        token_layout: "one 150 Hz frame contains four EnCodec v1 codebook indices; independent 1,024-way embedding tables and output heads",
        temporal_model: "pre-norm RMSNorm blocks with rotary positions, causal multi-head self-attention, and SwiGLU feed-forward layers",
        long_form_strategy: "2-second autoregressive chunks; 30-second rolling frame context; 256 recurrent memory tokens updated at chunk boundaries",
        conditioning: "global track metadata plus optional time-aligned section controls injected into frame hidden states",
        prediction: "four categorical next-frame codebook losses, teacher-forced during training and sampled per frame at inference",
        parameter_count,
        estimated_weight_bytes,
        estimated_kv_cache_bytes_batch_1,
        config,
        caveats: vec![
            "Rust training and generation are not available yet; they come from hmmly-ml.",
            "The reference dimensions are a portable starting configuration, not a hardware recommendation.",
            "Memory update and conditioning targets must be represented in codec-specific training examples before training.",
            "Memory and attention cache estimates exclude activations, gradients, optimizer states, and framework overhead.",
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_architecture_is_codec_compatible_and_has_reproducible_estimates() {
        let config = GeneratorConfig::default();
        assert!(config.validate().is_ok());
        assert_eq!(config.parameter_count().unwrap(), 129_191_424);
        assert_eq!(config.weight_bytes().unwrap(), 516_765_696);
        assert_eq!(config.kv_cache_bytes(1).unwrap(), 350_650_368);
        assert_eq!(config.kv_cache_bytes(2).unwrap(), 701_300_736);
    }

    #[test]
    fn rejects_codec_mismatch_and_invalid_attention_dimensions() {
        let config = GeneratorConfig {
            codebook_count: 8,
            ..GeneratorConfig::default()
        };
        assert!(config.validate().is_err());

        let config = GeneratorConfig {
            hidden_size: 770,
            ..GeneratorConfig::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn rejects_empty_recurrent_memory() {
        let config = GeneratorConfig {
            memory_tokens: 0,
            ..GeneratorConfig::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn rejects_context_shorter_than_generation_chunk() {
        let config = GeneratorConfig {
            context_frames: 100,
            ..GeneratorConfig::default()
        };
        assert!(config.validate().is_err());
    }
}
