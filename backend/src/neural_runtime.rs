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
pub fn rms_norm(input: &Tensor, weights: &[f32], epsilon: f64) -> Result<Tensor> {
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
    let mut processor = candle_transformers::generation::LogitsProcessor::new(
        seed, temperature, top_p,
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
