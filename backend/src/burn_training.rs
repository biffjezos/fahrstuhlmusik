//! Burn-native trainable Full-Song Transformer components.
//!
//! The module mirrors the reference architecture at the tensor-graph level:
//! four codebook embedding tables, pre-norm causal attention with rotary
//! positions, SwiGLU feed-forward layers, and four independent vocabulary
//! heads. It supports validated Safetensors v1 import and Burnpack model/Adam
//! checkpoint records; full job orchestration and parity gates remain open.

use anyhow::{anyhow, Context, Result};
use std::{fs, path::Path, time::{SystemTime, UNIX_EPOCH}};
use burn::{
    module::{Module, Param},
    nn::{
        loss::CrossEntropyLoss,
        Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig,
        RotaryEncoding, RotaryEncodingConfig,
    },
    optim::{AdamConfig, ModuleOptimizer},
    tensor::{
        activation::silu,
        module::attention,
        ops::AttentionModuleOptions,
        Device, Int, Tensor, TensorData,
    },
};

/// Training metadata supplied when saving a checkpoint.
#[derive(Debug, Clone)]
pub struct BurnCheckpointMetadata {
    pub model_id: String,
    pub config: crate::generator_architecture::GeneratorConfig,
    pub global_step: u64,
    pub epoch: u64,
    pub learning_rate: f64,
}

/// Metadata committed last after both Burn records have been written.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BurnCheckpointManifest {
    pub format_version: u32,
    pub model_id: String,
    pub config: crate::generator_architecture::GeneratorConfig,
    pub global_step: u64,
    pub epoch: u64,
    pub learning_rate: f64,
    pub model_file: String,
    pub optimizer_file: String,
}

fn safe_checkpoint_component(value: &str) -> bool {
    !value.is_empty() && value.len() <= 128
        && value.bytes().all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

/// Save model weights and Adam state as separate Burn burnpack records. A
/// versioned manifest is atomically replaced last, so readers never treat a
/// half-written pair as a committed checkpoint.
pub fn save_burn_checkpoint(
    model: &BurnFrameTransformer,
    optimizer: &ModuleOptimizer,
    directory: &Path,
    metadata: BurnCheckpointMetadata,
) -> Result<BurnCheckpointManifest> {
    metadata.config.validate()?;
    if !safe_checkpoint_component(&metadata.model_id)
        || !metadata.learning_rate.is_finite() || metadata.learning_rate <= 0.0 {
        return Err(anyhow!("Burn checkpoint identity or learning rate is invalid."));
    }
    fs::create_dir_all(directory)?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)
        .context("System clock is before Unix epoch")?.as_nanos();
    let model_file = format!("burn-model-{}-{nonce}.bpk", metadata.global_step);
    let optimizer_file = format!("burn-optimizer-{}-{nonce}.bpk", metadata.global_step);
    let model_temp = directory.join(format!(".{model_file}.pending.bpk"));
    let optimizer_temp = directory.join(format!(".{optimizer_file}.pending.bpk"));
    let model_path = directory.join(&model_file);
    let optimizer_path = directory.join(&optimizer_file);

    let result = (|| -> Result<()> {
        model.clone().save_file(&model_temp)?;
        optimizer.save(&optimizer_temp)?;
        fs::rename(&model_temp, &model_path)?;
        fs::rename(&optimizer_temp, &optimizer_path)?;
        let manifest = BurnCheckpointManifest {
            format_version: 1,
            model_id: metadata.model_id.clone(),
            config: metadata.config.clone(),
            global_step: metadata.global_step,
            epoch: metadata.epoch,
            learning_rate: metadata.learning_rate,
            model_file: model_file.clone(),
            optimizer_file: optimizer_file.clone(),
        };
        let manifest_temp = directory.join(".checkpoint.json.pending");
        fs::write(&manifest_temp, serde_json::to_vec_pretty(&manifest)?)?;
        fs::rename(manifest_temp, directory.join("checkpoint.json"))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&model_temp);
        let _ = fs::remove_file(&optimizer_temp);
    }
    result?;
    Ok(BurnCheckpointManifest {
        format_version: 1,
        model_id: metadata.model_id,
        config: metadata.config,
        global_step: metadata.global_step,
        epoch: metadata.epoch,
        learning_rate: metadata.learning_rate,
        model_file,
        optimizer_file,
    })
}

/// Restore the Burn model and its optimizer moments/step counters from a
/// committed checkpoint directory.
pub fn load_burn_checkpoint(
    directory: &Path,
    expected_model_id: Option<&str>,
    device: &Device,
) -> Result<(BurnCheckpointManifest, BurnFrameTransformer, ModuleOptimizer)> {
    let manifest_path = directory.join("checkpoint.json");
    let manifest: BurnCheckpointManifest = serde_json::from_slice(
        &fs::read(&manifest_path).with_context(|| format!("Cannot read {}", manifest_path.display()))?,
    )?;
    if manifest.format_version != 1
        || !safe_checkpoint_component(&manifest.model_id)
        || expected_model_id.is_some_and(|expected| expected != manifest.model_id)
        || !safe_checkpoint_component(manifest.model_file.trim_end_matches(".bpk"))
        || !safe_checkpoint_component(manifest.optimizer_file.trim_end_matches(".bpk"))
        || !manifest.model_file.ends_with(".bpk")
        || !manifest.optimizer_file.ends_with(".bpk")
        || !manifest.learning_rate.is_finite()
        || manifest.learning_rate <= 0.0
    {
        return Err(anyhow!("Burn checkpoint manifest is invalid or incompatible."));
    }
    manifest.config.validate()?;
    let config = &manifest.config;
    let sequence_length = usize::try_from(config.context_frames)?
        .checked_add(config.memory_tokens as usize)
        .ok_or_else(|| anyhow!("Burn checkpoint sequence length overflow."))?;
    let model = BurnFrameTransformer::new(
        config.layers as usize,
        config.hidden_size as usize,
        config.attention_heads as usize,
        config.feed_forward_size as usize,
        sequence_length,
        config.memory_tokens as usize,
        device,
    ).try_load_file(directory.join(&manifest.model_file))?;
    let optimizer = AdamConfig::new().init().load(directory.join(&manifest.optimizer_file))?;
    Ok((manifest, model, optimizer))
}

#[derive(Module, Debug)]
pub struct BurnSwiGlu {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl BurnSwiGlu {
    pub fn new(hidden_size: usize, feed_forward_size: usize, device: &Device) -> Self {
        Self {
            gate: LinearConfig::new(hidden_size, feed_forward_size).with_bias(false).init(device),
            up: LinearConfig::new(hidden_size, feed_forward_size).with_bias(false).init(device),
            down: LinearConfig::new(feed_forward_size, hidden_size).with_bias(false).init(device),
        }
    }

    pub fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        let gated = silu(self.gate.forward(input.clone())) * self.up.forward(input);
        self.down.forward(gated)
    }
}

/// One trainable pre-norm transformer layer. The attention kernel is Burn's
/// native scaled-dot-product attention, with causal masking handled by the
/// backend rather than materializing a quadratic mask tensor.
#[derive(Module, Debug)]
pub struct BurnTransformerBlock {
    query: Linear,
    key: Linear,
    value: Linear,
    attention_output: Linear,
    attention_norm: RmsNorm,
    feed_forward_norm: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
    rotary: RotaryEncoding,
    hidden_size: usize,
    attention_heads: usize,
}

impl BurnTransformerBlock {
    fn from_flat_cursor(
        cursor: &mut BurnParameterCursor<'_>,
        hidden_size: usize,
        attention_heads: usize,
        feed_forward_size: usize,
        max_sequence_length: usize,
        device: &Device,
    ) -> Result<Self> {
        let query = cursor.take_linear(hidden_size, hidden_size, device)?;
        let key = cursor.take_linear(hidden_size, hidden_size, device)?;
        let value = cursor.take_linear(hidden_size, hidden_size, device)?;
        let attention_output = cursor.take_linear(hidden_size, hidden_size, device)?;
        let gate = cursor.take_linear(hidden_size, feed_forward_size, device)?;
        let up = cursor.take_linear(hidden_size, feed_forward_size, device)?;
        let down = cursor.take_linear(feed_forward_size, hidden_size, device)?;
        let attention_norm = cursor.take_rms_norm(hidden_size, device)?;
        let feed_forward_norm = cursor.take_rms_norm(hidden_size, device)?;
        Ok(Self {
            query, key, value, attention_output, gate, up, down,
            attention_norm, feed_forward_norm,
            rotary: RotaryEncodingConfig::new(
                max_sequence_length, hidden_size / attention_heads,
            ).with_theta(10_000.0).init(device),
            hidden_size, attention_heads,
        })
    }


    pub fn new(
        hidden_size: usize,
        attention_heads: usize,
        feed_forward_size: usize,
        max_sequence_length: usize,
        device: &Device,
    ) -> Self {
        assert!(attention_heads > 0 && hidden_size.is_multiple_of(attention_heads));
        let head_dim = hidden_size / attention_heads;
        assert!(head_dim.is_multiple_of(2));
        Self {
            query: LinearConfig::new(hidden_size, hidden_size).with_bias(false).init(device),
            key: LinearConfig::new(hidden_size, hidden_size).with_bias(false).init(device),
            value: LinearConfig::new(hidden_size, hidden_size).with_bias(false).init(device),
            attention_output: LinearConfig::new(hidden_size, hidden_size).with_bias(false).init(device),
            attention_norm: RmsNormConfig::new(hidden_size).with_epsilon(1e-6).init(device),
            feed_forward_norm: RmsNormConfig::new(hidden_size).with_epsilon(1e-6).init(device),
            gate: LinearConfig::new(hidden_size, feed_forward_size).with_bias(false).init(device),
            up: LinearConfig::new(hidden_size, feed_forward_size).with_bias(false).init(device),
            down: LinearConfig::new(feed_forward_size, hidden_size).with_bias(false).init(device),
            rotary: RotaryEncodingConfig::new(max_sequence_length, head_dim).with_theta(10_000.0).init(device),
            hidden_size,
            attention_heads,
        }
    }

    pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let [batch, sequence, _] = input.dims();
        let normalized = self.attention_norm.forward(input.clone());
        let project = |layer: &Linear| {
            layer.forward(normalized.clone())
                .reshape([batch, sequence, self.attention_heads, self.hidden_size / self.attention_heads])
                .swap_dims(1, 2)
        };
        let query = self.rotary.forward(project(&self.query));
        let key = self.rotary.forward(project(&self.key));
        let value = project(&self.value);
        let attended = attention(
            query,
            key,
            value,
            None,
            None,
            AttentionModuleOptions { scale: None, softcap: None, is_causal: true },
        )
        .swap_dims(1, 2)
        .reshape([batch, sequence, self.hidden_size]);
        let residual = input + self.attention_output.forward(attended);
        let normalized = self.feed_forward_norm.forward(residual.clone());
        let gated = silu(self.gate.forward(normalized.clone())) * self.up.forward(normalized);
        residual + self.down.forward(gated)
    }
}

/// Mean teacher-forced categorical loss across the four independent
/// EnCodec codebooks. Inputs are [batch, sequence, 1024] logits and
/// [batch, sequence] integer targets for each codebook. Callers are
/// responsible for shifting targets and applying any dataset loss mask.
pub fn four_codebook_cross_entropy(
    logits: [Tensor<3>; 4],
    targets: [Tensor<2, Int>; 4],
) -> Tensor<1> {
    let device = logits[0].device();
    let criterion = CrossEntropyLoss::new(None, &device);
    let mut losses = Vec::with_capacity(4);
    for (head, target) in logits.into_iter().zip(targets) {
        let [batch, sequence, vocabulary] = head.dims();
        assert_eq!(vocabulary, 1024);
        assert_eq!(target.dims(), [batch, sequence]);
        let per_token = criterion.forward(
            head.reshape([batch * sequence, vocabulary]),
            target.reshape([batch * sequence]),
        );
        losses.push(per_token.mean());
    }
    (losses[0].clone() + losses[1].clone() + losses[2].clone() + losses[3].clone()) / 4.0
}

/// Checked reader for the canonical Full-Song Safetensors v1 flat parameter order.
struct BurnParameterCursor<'a> {
    values: &'a [f32],
    offset: usize,
}

impl<'a> BurnParameterCursor<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [f32]> {
        let end = self.offset.checked_add(count)
            .ok_or_else(|| anyhow!("Burn parameter offset overflow."))?;
        let values = self.values.get(self.offset..end)
            .ok_or_else(|| anyhow!("Burn parameter buffer is shorter than the Full-Song v1 layout."))?;
        self.offset = end;
        Ok(values)
    }

    fn take_linear(&mut self, input: usize, output: usize, device: &Device) -> Result<Linear> {
        let count = output.checked_mul(input)
            .ok_or_else(|| anyhow!("Burn linear parameter dimensions overflow."))?;
        let source = self.take(count)?;
        // Artifact matrices are [out, in]; Burn Linear stores [in, out].
        let mut transposed = vec![0.0f32; count];
        for out in 0..output {
            for input_index in 0..input {
                transposed[input_index * output + out] = source[out * input + input_index];
            }
        }
        let weight = Tensor::<2>::from_data(
            TensorData::new(transposed, [input, output]), device,
        );
        Ok(Linear { weight: Param::from_tensor(weight), bias: None })
    }

    fn take_embedding(&mut self, vocabulary: usize, hidden: usize, device: &Device) -> Result<Embedding> {
        let count = vocabulary.checked_mul(hidden)
            .ok_or_else(|| anyhow!("Burn embedding parameter dimensions overflow."))?;
        let values = self.take(count)?.to_vec();
        let weight = Tensor::<2>::from_data(
            TensorData::new(values, [vocabulary, hidden]), device,
        );
        Ok(Embedding { weight: Param::from_tensor(weight) })
    }

    fn take_rms_norm(&mut self, hidden: usize, device: &Device) -> Result<RmsNorm> {
        let values = self.take(hidden)?.to_vec();
        let gamma = Tensor::<1>::from_data(TensorData::new(values, [hidden]), device);
        Ok(RmsNorm { gamma: Param::from_tensor(gamma), epsilon: 1e-6 })
    }
}

/// Four-codebook causal frame model with independent prediction heads.
#[derive(Module, Debug)]
pub struct BurnFrameTransformer {
    embeddings: Vec<Embedding>,
    blocks: Vec<BurnTransformerBlock>,
    output_heads: Vec<Linear>,
    memory_bank: Param<Tensor<2>>,
    memory_update: BurnTransformerBlock,
    memory_tokens: usize,
    hidden_size: usize,
}

impl BurnFrameTransformer {
    /// Validate and load an on-disk Full-Song Safetensors artifact directly
    /// into Burn trainable parameters.
    pub fn from_safetensors_artifact(
        path: &Path,
        expected_model_id: Option<&str>,
        device: &Device,
    ) -> Result<(crate::neural_artifact::NeuralArtifactManifest, Self)> {
        let (manifest, flat_parameters) =
            crate::neural_artifact::load_f32_parameters(path, expected_model_id)?;
        let model = Self::from_flat_parameters(&flat_parameters, &manifest.config, device)?;
        Ok((manifest, model))
    }

    /// Build Burn trainable parameters from the exact flat Safetensors v1
    /// order shared with the Python reference and Candle inference runtime.
    /// The caller must provide an already integrity-checked F32 parameter
    /// vector from the artifact reader.
    pub fn from_flat_parameters(
        flat_parameters: &[f32],
        config: &crate::generator_architecture::GeneratorConfig,
        device: &Device,
    ) -> Result<Self> {
        config.validate()?;
        let expected = usize::try_from(config.parameter_count()?)
            .map_err(|_| anyhow!("Full-Song parameter count does not fit address space."))?;
        if flat_parameters.len() != expected {
            return Err(anyhow!(
                "Full-Song parameter count mismatch: expected {expected}, got {}.",
                flat_parameters.len(),
            ));
        }
        let hidden = config.hidden_size as usize;
        let feed_forward = config.feed_forward_size as usize;
        let heads = config.attention_heads as usize;
        let memory_tokens = config.memory_tokens as usize;
        let max_sequence = (config.context_frames as usize)
            .checked_add(memory_tokens)
            .ok_or_else(|| anyhow!("Burn rotary sequence length overflow."))?;
        let mut cursor = BurnParameterCursor { values: flat_parameters, offset: 0 };

        let mut embeddings = Vec::with_capacity(4);
        for _ in 0..4 {
            embeddings.push(cursor.take_embedding(1024, hidden, device)?);
        }
        let mut output_heads = Vec::with_capacity(4);
        for _ in 0..4 {
            output_heads.push(cursor.take_linear(hidden, 1024, device)?);
        }
        let mut blocks = Vec::with_capacity(config.layers as usize);
        for _ in 0..config.layers {
            blocks.push(BurnTransformerBlock::from_flat_cursor(
                &mut cursor, hidden, heads, feed_forward, max_sequence, device,
            )?);
        }
        let memory_values = cursor.take(memory_tokens.checked_mul(hidden)
            .ok_or_else(|| anyhow!("Burn memory parameter dimensions overflow."))?)?.to_vec();
        let memory_bank = Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(memory_values, [memory_tokens, hidden]), device,
        ));
        let memory_update = BurnTransformerBlock::from_flat_cursor(
            &mut cursor, hidden, heads, feed_forward, memory_tokens, device,
        )?;
        if cursor.offset != flat_parameters.len() {
            return Err(anyhow!("Burn parameter reader did not consume the entire Full-Song v1 vector."));
        }
        Ok(Self {
            embeddings, blocks, output_heads, memory_bank, memory_update,
            memory_tokens, hidden_size: hidden,
        })
    }

    pub fn new(
        layers: usize,
        hidden_size: usize,
        attention_heads: usize,
        feed_forward_size: usize,
        max_sequence_length: usize,
        memory_tokens: usize,
        device: &Device,
    ) -> Self {
        assert!(layers > 0 && memory_tokens > 0);
        let embeddings = (0..4)
            .map(|_| EmbeddingConfig::new(1024, hidden_size).init(device))
            .collect();
        let blocks = (0..layers)
            .map(|_| BurnTransformerBlock::new(
                hidden_size, attention_heads, feed_forward_size, max_sequence_length, device,
            ))
            .collect();
        let output_heads = (0..4)
            .map(|_| LinearConfig::new(hidden_size, 1024).with_bias(false).init(device))
            .collect();
        let memory_bank = Param::from_tensor(Tensor::<2>::zeros([memory_tokens, hidden_size], device));
        let memory_update = BurnTransformerBlock::new(
            hidden_size, attention_heads, feed_forward_size, memory_tokens, device,
        );
        Self { embeddings, blocks, output_heads, memory_bank, memory_update, memory_tokens, hidden_size }
    }

    /// Inputs are one [batch, sequence] integer tensor per EnCodec codebook.
    /// Returns four [batch, sequence, 1024] logits tensors and updated
    /// recurrent memory [batch, memory_tokens, hidden].
    pub fn forward_with_memory(
        &self,
        input_ids: [Tensor<2, Int>; 4],
        memory: Option<Tensor<3>>,
        memory_update_start: usize,
    ) -> ([Tensor<3>; 4], Tensor<3>) {
        let [batch, sequence] = input_ids[0].dims();
        assert!(sequence > 0 && memory_update_start < sequence);
        let mut embedded = self.embeddings[0].forward(input_ids[0].clone());
        for (embedding, ids) in self.embeddings.iter().zip(&input_ids).skip(1) {
            embedded = embedded + embedding.forward(ids.clone());
        }
        let memory = match memory {
            Some(memory) => {
                assert_eq!(memory.dims(), [batch, self.memory_tokens, self.hidden_size]);
                memory
            }
            None => self.memory_bank.val()
                .unsqueeze::<3>()
                .expand([batch, self.memory_tokens, self.hidden_size]),
        };
        let mut hidden = Tensor::cat(vec![memory, embedded], 1);
        for block in &self.blocks {
            hidden = block.forward(hidden);
        }
        let memory_output = hidden.clone().slice([
            0..batch, 0..self.memory_tokens, 0..self.hidden_size,
        ]);
        let audio_output = hidden.slice([
            0..batch, self.memory_tokens..(self.memory_tokens + sequence), 0..self.hidden_size,
        ]);
        let current_audio = audio_output.clone().slice([
            0..batch, memory_update_start..sequence, 0..self.hidden_size,
        ]);
        let audio_summary = current_audio.mean_dim(1);
        let memory_input = memory_output + audio_summary;
        let updated_memory = self.memory_update.forward(memory_input);
        let logits = [
            self.output_heads[0].forward(audio_output.clone()),
            self.output_heads[1].forward(audio_output.clone()),
            self.output_heads[2].forward(audio_output.clone()),
            self.output_heads[3].forward(audio_output),
        ];
        (logits, updated_memory)
    }

    pub fn forward(&self, input_ids: [Tensor<2, Int>; 4]) -> [Tensor<3>; 4] {
        self.forward_with_memory(input_ids, None, 0).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::optim::GradientsParams;

    fn tiny_inputs(device: &Device) -> [Tensor<2, Int>; 4] {
        [
            Tensor::<2, Int>::from_data([[1i32, 2, 3]], device),
            Tensor::<2, Int>::from_data([[4i32, 5, 6]], device),
            Tensor::<2, Int>::from_data([[7i32, 8, 9]], device),
            Tensor::<2, Int>::from_data([[10i32, 11, 12]], device),
        ]
    }

    #[test]
    fn burn_imports_canonical_flat_safetensors_layout() -> Result<()> {
        use crate::generator_architecture::GeneratorConfig;
        let device = Device::flex();
        let config = GeneratorConfig {
            layers: 2, hidden_size: 128, attention_heads: 8,
            feed_forward_size: 256, context_frames: 300, chunk_frames: 300,
            memory_tokens: 8, ..GeneratorConfig::default()
        };
        let flat = vec![0.0f32; config.parameter_count()? as usize];
        let model = BurnFrameTransformer::from_flat_parameters(&flat, &config, &device)?;
        let (logits, memory) = model.forward_with_memory(tiny_inputs(&device), None, 1);
        assert!(logits.iter().all(|head| head.dims() == [1, 3, 1024]));
        assert_eq!(memory.dims(), [1, 8, 128]);
        assert!(BurnFrameTransformer::from_flat_parameters(
            &flat[..flat.len() - 1], &config, &device,
        ).is_err());
        Ok(())
    }

    #[test]
    fn burn_loads_validated_safetensors_artifact_end_to_end() -> Result<()> {
        use crate::generator_architecture::GeneratorConfig;
        let root = std::env::temp_dir().join(format!("burn-full-song-loader-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let config = GeneratorConfig {
            layers: 2, hidden_size: 128, attention_heads: 8,
            feed_forward_size: 256, context_frames: 300, chunk_frames: 300,
            memory_tokens: 8, ..GeneratorConfig::default()
        };
        let receipt = crate::neural_artifact::initialize(&root, "burn-loader-test", config, 13)?;
        let artifact_path = Path::new(&receipt.artifact_path);
        let device = Device::flex();
        let (manifest, model) = BurnFrameTransformer::from_safetensors_artifact(
            artifact_path, Some("burn-loader-test"), &device,
        )?;
        assert_eq!(manifest.model_id, "burn-loader-test");
        let (logits, memory) = model.forward_with_memory(tiny_inputs(&device), None, 1);
        assert!(logits.iter().all(|head| head.dims() == [1, 3, 1024]));
        assert_eq!(memory.dims(), [1, 8, 128]);
        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn burn_checkpoint_round_trips_model_and_adam_state() -> Result<()> {
        use crate::generator_architecture::GeneratorConfig;
        let root = std::env::temp_dir().join(format!("burn-training-checkpoint-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let config = GeneratorConfig {
            layers: 2, hidden_size: 128, attention_heads: 8,
            feed_forward_size: 256, context_frames: 300, chunk_frames: 300,
            memory_tokens: 8, ..GeneratorConfig::default()
        };
        let device = Device::flex().autodiff();
        let mut model = BurnFrameTransformer::new(2, 128, 8, 256, 308, 8, &device);
        let mut optimizer = AdamConfig::new().init();
        let (logits, _) = model.forward_with_memory(tiny_inputs(&device), None, 1);
        let loss = four_codebook_cross_entropy(logits, tiny_inputs(&device));
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(1e-4, model, gradients);

        let saved = save_burn_checkpoint(
            &model, &optimizer, &root, BurnCheckpointMetadata {
                model_id: "checkpoint-test".to_owned(), config: config.clone(),
                global_step: 17, epoch: 2, learning_rate: 1e-4,
            },
        )?;
        let (loaded, mut restored_model, mut restored_optimizer) =
            load_burn_checkpoint(&root, Some("checkpoint-test"), &device)?;
        assert_eq!(loaded.global_step, saved.global_step);
        assert_eq!(loaded.epoch, 2);
        let (restored_logits, _) = restored_model.forward_with_memory(tiny_inputs(&device), None, 1);
        let restored_loss = four_codebook_cross_entropy(restored_logits, tiny_inputs(&device));
        let restored_gradients = GradientsParams::from_grads(restored_loss.backward(), &restored_model);
        restored_model = restored_optimizer.step(1e-4, restored_model, restored_gradients);
        let (next_logits, next_memory) =
            restored_model.forward_with_memory(tiny_inputs(&device), None, 1);
        assert!(next_logits.iter().all(|head| head.dims() == [1, 3, 1024]));
        assert_eq!(next_memory.dims(), [1, 8, 128]);
        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn burn_swiglu_supports_an_adam_training_step() {
        let device = Device::flex().autodiff();
        device.seed(42);
        let mut model = BurnSwiGlu::new(8, 16, &device);
        let mut optimizer = AdamConfig::new().init();
        let input = Tensor::<2>::from_floats([[1.0, -0.5, 0.25, 2.0, 0.0, 1.5, -1.0, 0.75]], &device);
        let target = Tensor::<2>::zeros([1, 8], &device);

        let prediction = model.forward(input);
        let loss = (prediction - target).powf_scalar(2.0).mean();
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(1e-3, model, gradients);

        let probe = Tensor::<2>::from_floats([[1.0, -0.5, 0.25, 2.0, 0.0, 1.5, -1.0, 0.75]], &device);
        assert_eq!(model.forward(probe).dims(), [1, 8]);
    }

    #[test]
    fn burn_frame_transformer_runs_full_four_head_autodiff_step() {
        let device = Device::flex().autodiff();
        device.seed(7);
        let mut model = BurnFrameTransformer::new(2, 16, 4, 32, 16, 4, &device);
        let mut optimizer = AdamConfig::new().init();
        let (logits, memory) = model.forward_with_memory(tiny_inputs(&device), None, 1);
        assert!(logits.iter().all(|head| head.dims() == [1, 3, 1024]));
        assert_eq!(memory.dims(), [1, 4, 16]);
        let loss = four_codebook_cross_entropy(logits, tiny_inputs(&device));
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(1e-4, model, gradients);
        let supplied_memory = Tensor::<3>::zeros([1, 4, 16], &device);
        let (after, next_memory) = model.forward_with_memory(tiny_inputs(&device), Some(supplied_memory), 1);
        assert!(after.iter().all(|head| head.dims() == [1, 3, 1024]));
        assert_eq!(next_memory.dims(), [1, 4, 16]);
    }
}
