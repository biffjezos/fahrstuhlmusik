//! Rust-native Full-Song neural primitives.
//!
//! Candle owns inference-side tensor execution. Burn's autodiff backend is
//! enabled separately for the trainable model; keeping these low-level
//! parameter contracts independent lets both frameworks consume the same
//! versioned flat Safetensors parameter layout during the transition.
use anyhow::{anyhow, Result};
use candle_core::{Device, Tensor};

/// Apply a dense projection using the Full-Song row-major [out, in] weight
/// convention used by the architecture and Safetensors parameter layout.
pub fn linear(input: &Tensor, weights: &[f32], output_size: usize) -> Result<Tensor> {
    let dims = input.dims();
    if dims.len() != 2 {
        return Err(anyhow!("Full-Song linear input must have shape [sequence, hidden]."));
    }
    let input_size = dims[1];
    if input_size == 0 || output_size == 0
        || weights.len() != output_size.checked_mul(input_size)
            .ok_or_else(|| anyhow!("Linear weight dimensions overflow."))?
    {
        return Err(anyhow!("Full-Song linear weight shape does not match its input."));
    }
    let device = input.device();
    let weight = Tensor::from_vec(weights.to_vec(), (output_size, input_size), device)?;
    Ok(input.matmul(&weight.t()?)?)
}

/// RMSNorm over the hidden dimension, matching the epsilon used by the
/// transitional reference implementation.
pub fn rms_norm(input: &Tensor, weights: &[f32], epsilon: f32) -> Result<Tensor> {
    let dims = input.dims();
    if dims.len() != 2 || dims[1] == 0 || weights.len() != dims[1] {
        return Err(anyhow!("Full-Song RMSNorm expects [sequence, hidden] and one scale per hidden unit."));
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(anyhow!("RMSNorm epsilon must be finite and positive."));
    }
    let scale = Tensor::from_vec(weights.to_vec(), dims[1], input.device())?;
    Ok(candle_nn::ops::rms_norm(input, &scale, epsilon)?)
}



/// Sum the four independent EnCodec codebook embeddings into frame states.
/// Structural IDs (BOS/EOS/PAD) are mapped to zero vectors, never clamped
/// into a learned codebook row.
pub fn frame_embeddings(
    input_ids: &[[u16; 4]],
    embedding_weights: [&[f32]; 4],
    hidden_size: usize,
    device: &Device,
) -> Result<Tensor> {
    if input_ids.is_empty() || hidden_size == 0 {
        return Err(anyhow!("Frame embedding input and hidden size must be non-empty."));
    }
    if input_ids.iter().flatten().any(|token| *token > 1026) {
        return Err(anyhow!("Frame input contains an unknown structural or codebook token ID."));
    }
    let sequence = input_ids.len();
    let mut combined = Tensor::zeros((sequence, hidden_size), candle_core::DType::F32, device)?;
    for book in 0..4 {
        if embedding_weights[book].len() != 1024usize.checked_mul(hidden_size)
            .ok_or_else(|| anyhow!("Embedding table dimensions overflow."))?
        {
            return Err(anyhow!("Each codebook embedding must have shape [1024, hidden_size]."));
        }
        let safe_ids: Vec<u32> = input_ids.iter()
            .map(|frame| u32::from(frame[book].min(1023)))
            .collect();
        let mask: Vec<f32> = input_ids.iter()
            .map(|frame| if frame[book] < 1024 { 1.0 } else { 0.0 })
            .collect();
        let table = Tensor::from_vec(
            embedding_weights[book].to_vec(), (1024, hidden_size), device,
        )?;
        let indices = Tensor::from_vec(safe_ids, sequence, device)?;
        let mask = Tensor::from_vec(mask, (sequence, 1), device)?;
        let embedded = table.index_select(&indices, 0)?.broadcast_mul(&mask)?;
        combined = combined.broadcast_add(&embedded)?;
    }
    Ok(combined)
}

/// Project hidden states through the four independent 1,024-way codebook
/// output heads. The returned vector is ordered by codebook index.
pub fn four_codebook_logits(
    hidden_states: &Tensor,
    output_weights: [&[f32]; 4],
) -> Result<Vec<Tensor>> {
    let mut logits = Vec::with_capacity(4);
    for weights in output_weights {
        logits.push(linear(hidden_states, weights, 1024)?);
    }
    Ok(logits)
}

/// Apply the reference split-half RoPE convention to [heads, sequence, head_dim].
fn apply_rope_heads(input: &Tensor) -> Result<Tensor> {
    let (_heads, sequence, head_dim) = input.dims3()?;
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(anyhow!("RoPE requires a non-zero even attention head dimension."));
    }
    let half = head_dim / 2;
    let frequencies: Vec<f32> = (0..half)
        .map(|index| 10_000.0f32.powf(-(index as f32) / half as f32))
        .collect();
    let positions = Tensor::arange(0u32, sequence as u32, input.device())?
        .to_dtype(candle_core::DType::F32)?
        .reshape((sequence, 1))?;
    let frequencies = Tensor::from_vec(frequencies, (1, half), input.device())?;
    let angles = positions.matmul(&frequencies)?;
    let cos = angles.cos()?.reshape((1, sequence, half))?;
    let sin = angles.sin()?.reshape((1, sequence, half))?;
    let left = input.narrow(2, 0, half)?;
    let right = input.narrow(2, half, half)?;
    let left_rotated = left.broadcast_mul(&cos)?.broadcast_sub(&right.broadcast_mul(&sin)?)?;
    let right_rotated = right.broadcast_mul(&cos)?.broadcast_add(&left.broadcast_mul(&sin)?)?;
    Ok(Tensor::cat(&[&left_rotated, &right_rotated], 2)?)
}

/// One pre-normalized multi-head causal self-attention residual block with
/// RoPE and an explicit upper-triangular mask. Input and projections are
/// [sequence, hidden] and [hidden, hidden] respectively.
pub fn causal_attention_residual(
    input: &Tensor,
    norm_weights: &[f32],
    query_weights: &[f32],
    key_weights: &[f32],
    value_weights: &[f32],
    output_weights: &[f32],
    attention_heads: usize,
) -> Result<Tensor> {
    let dims = input.dims();
    if dims.len() != 2 || attention_heads == 0 || !dims[1].is_multiple_of(attention_heads) {
        return Err(anyhow!("Causal attention expects [sequence, hidden] with hidden divisible by attention heads."));
    }
    let (sequence, hidden) = (dims[0], dims[1]);
    let head_dim = hidden / attention_heads;
    if sequence == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(anyhow!("Causal attention requires non-empty sequence and even head dimension."));
    }
    let normalized = rms_norm(input, norm_weights, 1e-6)?;
    let project = |weights: &[f32]| -> Result<Tensor> {
        Ok(linear(&normalized, weights, hidden)?
            .reshape((sequence, attention_heads, head_dim))?
            .transpose(0, 1)?)
    };
    let query = apply_rope_heads(&project(query_weights)?)?;
    let key = apply_rope_heads(&project(key_weights)?)?;
    let value = project(value_weights)?;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let scores = query.matmul(&key.transpose(1, 2)?)?.affine(scale, 0.0)?;
    let mut mask = vec![0.0f32; sequence * sequence];
    for row in 0..sequence {
        for column in (row + 1)..sequence {
            mask[row * sequence + column] = -1.0e9;
        }
    }
    let mask = Tensor::from_vec(mask, (1, sequence, sequence), input.device())?;
    let probabilities = candle_nn::ops::softmax_last_dim(&scores.broadcast_add(&mask)?)?;
    let attended = probabilities.matmul(&value)?
        .transpose(0, 1)?
        .contiguous()?
        .reshape((sequence, hidden))?;
    let projected = linear(&attended, output_weights, hidden)?;
    Ok(input.broadcast_add(&projected)?)
}

/// One pre-normalized SwiGLU feed-forward residual block. Matrices use the
/// architecture's [out, in] row-major convention.
pub fn swiglu_residual(
    input: &Tensor,
    norm_weights: &[f32],
    gate_weights: &[f32],
    up_weights: &[f32],
    down_weights: &[f32],
    feed_forward_size: usize,
) -> Result<Tensor> {
    let hidden = *input.dims().get(1)
        .ok_or_else(|| anyhow!("SwiGLU input must be rank two."))?;
    if feed_forward_size == 0 {
        return Err(anyhow!("SwiGLU feed-forward dimension must be positive."));
    }
    let normalized = rms_norm(input, norm_weights, 1e-6)?;
    let gate = linear(&normalized, gate_weights, feed_forward_size)?.silu()?;
    let up = linear(&normalized, up_weights, feed_forward_size)?;
    let gated = gate.broadcast_mul(&up)?;
    let projected = linear(&gated, down_weights, hidden)?;
    Ok(input.broadcast_add(&projected)?)
}



/// Borrowed view of one Full-Song transformer block in the canonical flat
/// parameter order: Q/K/V/O, gate/up/down, then the two RMSNorm scales.
#[derive(Clone, Copy)]
pub struct TransformerBlockWeights<'a> {
    pub query: &'a [f32], pub key: &'a [f32], pub value: &'a [f32], pub output: &'a [f32],
    pub gate: &'a [f32], pub up: &'a [f32], pub down: &'a [f32],
    pub norm_attention: &'a [f32], pub norm_feed_forward: &'a [f32],
}

struct ParameterCursor<'a> { values: &'a [f32], offset: usize }
impl<'a> ParameterCursor<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [f32]> {
        let end = self.offset.checked_add(count).ok_or_else(|| anyhow!("Full-Song parameter offset overflow."))?;
        let slice = self.values.get(self.offset..end).ok_or_else(|| anyhow!("Full-Song parameter buffer is shorter than its architecture layout."))?;
        self.offset = end;
        Ok(slice)
    }
    fn take_block(&mut self, hidden: usize, feed_forward: usize) -> Result<TransformerBlockWeights<'a>> {
        let matrix = hidden.checked_mul(hidden).ok_or_else(|| anyhow!("Transformer matrix size overflow."))?;
        let feed_forward_matrix = feed_forward.checked_mul(hidden).ok_or_else(|| anyhow!("Feed-forward matrix size overflow."))?;
        Ok(TransformerBlockWeights {
            query: self.take(matrix)?, key: self.take(matrix)?, value: self.take(matrix)?, output: self.take(matrix)?,
            gate: self.take(feed_forward_matrix)?, up: self.take(feed_forward_matrix)?, down: self.take(feed_forward_matrix)?,
            norm_attention: self.take(hidden)?, norm_feed_forward: self.take(hidden)?,
        })
    }
}

/// Run one complete pre-norm Transformer block (causal attention + SwiGLU).
pub fn transformer_block(input: &Tensor, weights: TransformerBlockWeights<'_>, attention_heads: usize, feed_forward_size: usize) -> Result<Tensor> {
    let attended = causal_attention_residual(input, weights.norm_attention, weights.query, weights.key, weights.value, weights.output, attention_heads)?;
    swiglu_residual(&attended, weights.norm_feed_forward, weights.gate, weights.up, weights.down, feed_forward_size)
}

/// Execute the complete Full-Song frame Transformer for one unbatched sequence.
/// The parameter order matches neural_artifact's flat Safetensors v1 contract.
/// Returns four [sequence, 1024] logits tensors and updated recurrent memory.
pub fn full_song_forward(
    flat_parameters: &[f32],
    config: &crate::generator_architecture::GeneratorConfig,
    input_ids: &[[u16; 4]],
    memory: Option<&Tensor>,
    memory_update_start: usize,
    device: &Device,
) -> Result<(Vec<Tensor>, Tensor)> {
    config.validate()?;
    let expected = usize::try_from(config.parameter_count()?).map_err(|_| anyhow!("Full-Song parameter count does not fit address space."))?;
    if flat_parameters.len() != expected || input_ids.is_empty() {
        return Err(anyhow!("Full-Song parameter count or input sequence length is invalid."));
    }
    if memory_update_start >= input_ids.len() {
        return Err(anyhow!("Memory update must include at least one current audio frame."));
    }
    let hidden = config.hidden_size as usize;
    let feed_forward = config.feed_forward_size as usize;
    let memory_tokens = config.memory_tokens as usize;
    let embedding_size = (config.codebook_size as usize).checked_mul(hidden).ok_or_else(|| anyhow!("Embedding size overflow."))?;
    let mut cursor = ParameterCursor { values: flat_parameters, offset: 0 };
    let embeddings: [&[f32]; 4] = [cursor.take(embedding_size)?, cursor.take(embedding_size)?, cursor.take(embedding_size)?, cursor.take(embedding_size)?];
    let heads: [&[f32]; 4] = [cursor.take(embedding_size)?, cursor.take(embedding_size)?, cursor.take(embedding_size)?, cursor.take(embedding_size)?];
    let mut blocks = Vec::with_capacity(config.layers as usize);
    for _ in 0..config.layers { blocks.push(cursor.take_block(hidden, feed_forward)?); }
    let memory_bank = cursor.take(memory_tokens.checked_mul(hidden).ok_or_else(|| anyhow!("Memory bank size overflow."))?)?;
    let memory_block = cursor.take_block(hidden, feed_forward)?;
    if cursor.offset != flat_parameters.len() { return Err(anyhow!("Full-Song parameter buffer has trailing values beyond its architecture layout.")); }

    let memory_state = match memory {
        Some(state) if state.dims() == [memory_tokens, hidden] => state.clone(),
        Some(_) => return Err(anyhow!("Recurrent memory shape does not match the model configuration.")),
        None => Tensor::from_vec(memory_bank.to_vec(), (memory_tokens, hidden), device)?,
    };
    let embedded = frame_embeddings(input_ids, embeddings, hidden, device)?;
    let mut combined = Tensor::cat(&[&memory_state, &embedded], 0)?;
    for block in blocks { combined = transformer_block(&combined, block, config.attention_heads as usize, feed_forward)?; }
    let memory_output = combined.narrow(0, 0, memory_tokens)?;
    let audio_output = combined.narrow(0, memory_tokens, input_ids.len())?;
        let current_audio = audio_output.narrow(0, memory_update_start, input_ids.len() - memory_update_start)?;
    let summary = current_audio.mean_keepdim(0)?;
    let memory_input = memory_output.broadcast_add(&summary)?;
    let updated_memory = transformer_block(&memory_input, memory_block, config.attention_heads as usize, feed_forward)?;
    let logits = four_codebook_logits(&audio_output, heads)?;
    Ok((logits, updated_memory))
}

/// Sample one EnCodec codebook index from a single 1,024-way logit vector.
/// Candle's transformer sampling implementation owns temperature and
/// nucleus-filter handling so the generation path does not reimplement it.
pub fn sample_codebook(
    logits: &Tensor,
    seed: u64,
    temperature: Option<f64>,
    top_p: Option<f64>,
) -> Result<u16> {
    if logits.dims() != [1024] {
        return Err(anyhow!("Full-Song codebook logits must have exactly 1,024 entries."));
    }
    if temperature.is_some_and(|value| !value.is_finite() || value < 0.0)
        || top_p.is_some_and(|value| !value.is_finite() || value <= 0.0 || value > 1.0)
    {
        return Err(anyhow!("Sampling temperature or top-p is outside its supported range."));
    }
    // Match the common CLI convention: zero temperature requests greedy
    // decoding and is represented as `None` in Candle's sampling API.
    let effective_temperature = temperature.filter(|value| *value > 0.0);
    let mut processor = candle_transformers::generation::LogitsProcessor::new(
        seed, effective_temperature, top_p,
    );
    let token = processor.sample(logits)?;
    u16::try_from(token).map_err(|_| anyhow!("Sampled codebook index exceeds u16."))
}

/// A CPU device helper for deterministic reference tests and environments
/// without an accelerator. Production callers may pass a Candle CUDA device.
pub fn cpu_device() -> Device {
    Device::Cpu
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burn_flex_autodiff_computes_finite_parameter_gradients() {
        use burn::tensor::{Device as BurnDevice, Tensor as BurnTensor};

        // Burn owns training/autodiff; Candle owns the inference primitives
        // above. This CPU fixture guards the framework boundary itself.
        let device = BurnDevice::flex().autodiff();
        let parameter = BurnTensor::<1>::from_floats([2.0, 3.0], &device).require_grad();
        let loss = (parameter.clone() * parameter.clone()).sum();
        let gradients = loss.backward();
        let gradient = parameter.grad(&gradients).expect("tracked Burn parameter gradient");
        assert_eq!(gradient.try_into_vec_as::<f32>().unwrap(), vec![4.0, 6.0]);
    }

    #[test]
    fn linear_uses_row_major_output_by_input_weights() -> Result<()> {
        let input = Tensor::new(&[[1f32, 2.], [3., 4.]], &Device::Cpu)?;
        // Two output rows: [1, 0] and [0, 2].
        let output = linear(&input, &[1., 0., 0., 2.], 2)?;
        assert_eq!(output.to_vec2::<f32>()?, &[[1., 4.], [3., 8.]]);
        Ok(())
    }

    #[test]
    fn full_song_forward_consumes_the_canonical_parameter_layout() -> Result<()> {
        use crate::generator_architecture::GeneratorConfig;
        let config = GeneratorConfig { layers: 2, hidden_size: 128, attention_heads: 8, feed_forward_size: 256, context_frames: 300, chunk_frames: 300, memory_tokens: 8, ..GeneratorConfig::default() };
        let parameters = vec![0.0f32; config.parameter_count()? as usize];
        let ids = [[1024u16; 4], [1u16; 4], [2u16; 4]];
        let (logits, memory) = full_song_forward(&parameters, &config, &ids, None, 1, &Device::Cpu)?;
        assert_eq!(logits.len(), 4);
        assert!(logits.iter().all(|tensor| tensor.dims() == [3, 1024]));
        assert_eq!(memory.dims(), &[8, 128]);
        assert!(full_song_forward(&parameters[..parameters.len() - 1], &config, &ids, None, 1, &Device::Cpu).is_err());
        Ok(())
    }

    #[test]
    fn four_codebook_embeddings_sum_and_ignore_structural_tokens() -> Result<()> {
        let tables: [Vec<f32>; 4] = std::array::from_fn(|book| {
            let mut values = vec![0.0; 1024 * 2];
            values[2] = (book + 1) as f32;
            values[3] = 10.0 * (book + 1) as f32;
            values
        });
        let weights = [
            tables[0].as_slice(), tables[1].as_slice(),
            tables[2].as_slice(), tables[3].as_slice(),
        ];
        let ids = [[1u16, 1, 1, 1], [1024, 1025, 1026, 1024]];
        let embedded = frame_embeddings(&ids, weights, 2, &Device::Cpu)?;
        let values = embedded.to_vec2::<f32>()?;
        assert_eq!(values, vec![vec![10.0, 100.0], vec![0.0, 0.0]]);
        Ok(())
    }

    #[test]
    fn four_output_heads_produce_independent_vocab_logits() -> Result<()> {
        let hidden = Tensor::new(&[[1f32, 2.]], &Device::Cpu)?;
        let heads: [Vec<f32>; 4] = std::array::from_fn(|book| {
            let mut values = vec![0.0; 1024 * 2];
            values[0] = (book + 1) as f32;
            values[1] = 0.0;
            values
        });
        let logits = four_codebook_logits(&hidden, [
            &heads[0], &heads[1], &heads[2], &heads[3],
        ])?;
        assert_eq!(logits.len(), 4);
        for (book, values) in logits.iter().enumerate() {
            assert_eq!(values.dims(), &[1, 1024]);
            assert_eq!(values.to_vec2::<f32>()?[0][0], (book + 1) as f32);
        }
        Ok(())
    }

    #[test]
    fn causal_attention_never_reads_future_frames() -> Result<()> {
        let input = Tensor::new(&[[1f32, 1.], [-1., 1.], [1., -1.]], &Device::Cpu)?;
        let identity = [1f32, 0., 0., 1.];
        let zeros = [0f32; 4];
        let output = causal_attention_residual(
            &input, &[1., 1.], &zeros, &zeros, &identity, &identity, 1,
        )?;
        let rows = output.to_vec2::<f32>()?;
        assert!((rows[0][0] - 2.0).abs() < 1e-4);
        assert!((rows[0][1] - 2.0).abs() < 1e-4);
        assert!((rows[1][0] + 1.0).abs() < 1e-4);
        assert!((rows[1][1] - 2.0).abs() < 1e-4);
        assert!((rows[2][0] - 4.0 / 3.0).abs() < 1e-4);
        assert!((rows[2][1] + 2.0 / 3.0).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn rejects_odd_attention_head_dimension() -> Result<()> {
        let input = Tensor::zeros((2, 3), candle_core::DType::F32, &Device::Cpu)?;
        assert!(causal_attention_residual(
            &input, &[1.; 3], &[0.; 9], &[0.; 9], &[0.; 9], &[0.; 9], 1,
        ).is_err());
        Ok(())
    }

    #[test]
    fn rms_norm_preserves_shape_and_scales_hidden_units() -> Result<()> {
        let input = Tensor::new(&[[3f32, 4.]], &Device::Cpu)?;
        let output = rms_norm(&input, &[1., 1.], 1e-6)?;
        let values = output.to_vec2::<f32>()?;
        assert_eq!(values.len(), 1);
        assert_eq!(values[0].len(), 2);
        assert!((values[0][0] - 0.848528).abs() < 1e-4);
        assert!((values[0][1] - 1.131371).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn zero_swiglu_weights_leave_the_residual_unchanged() -> Result<()> {
        let input = Tensor::new(&[[1f32, -2.], [0.5, 3.]], &Device::Cpu)?;
        let output = swiglu_residual(
            &input, &[1., 1.],
            &[0.; 6], &[0.; 6], &[0.; 6], 3,
        )?;
        let actual = output.to_vec2::<f32>()?;
        let expected = input.to_vec2::<f32>()?;
        for (actual_row, expected_row) in actual.iter().zip(expected.iter()) {
            for (a, e) in actual_row.iter().zip(expected_row.iter()) {
                assert!((a - e).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn transformer_sampler_selects_the_maximum_at_zero_temperature() -> Result<()> {
        let mut values = vec![0f32; 1024];
        values[37] = 9.0;
        let logits = Tensor::from_vec(values, 1024, &Device::Cpu)?;
        assert_eq!(sample_codebook(&logits, 7, Some(0.0), None)?, 37);
        Ok(())
    }

    #[test]
    fn rejects_invalid_sampling_shapes_and_settings() -> Result<()> {
        let logits = Tensor::zeros(1024, candle_core::DType::F32, &Device::Cpu)?;
        assert!(sample_codebook(&logits, 1, Some(-1.0), None).is_err());
        let wrong_shape = Tensor::zeros(16, candle_core::DType::F32, &Device::Cpu)?;
        assert!(sample_codebook(&wrong_shape, 1, None, None).is_err());
        Ok(())
    }

    #[test]
    fn rejects_mismatched_projection_shapes() {
        let input = Tensor::new(&[[1f32, 2.]], &Device::Cpu).unwrap();
        assert!(linear(&input, &[1., 2., 3.], 2).is_err());
    }
}
