//! Burn-side trainable Full-Song building blocks.
//!
//! The training implementation is being brought up alongside Candle inference.
//! This module intentionally starts with the shared SwiGLU FFN block; the
//! full attention/memory model and checkpointed training loop remain follow-up
//! work, guarded by the parity tests in MODEL_DEVELOPMENT_PLAN.md.
use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    tensor::{activation::silu, Device, Tensor},
};

#[derive(Module, Debug)]
pub struct BurnSwiGlu {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl BurnSwiGlu {
    pub fn new(hidden_size: usize, feed_forward_size: usize, device: &Device) -> Self {
        Self {
            gate: LinearConfig::new(hidden_size, feed_forward_size).init(device),
            up: LinearConfig::new(hidden_size, feed_forward_size).init(device),
            down: LinearConfig::new(feed_forward_size, hidden_size).init(device),
        }
    }

    pub fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        let gated = silu(self.gate.forward(input.clone())) * self.up.forward(input);
        self.down.forward(gated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::optim::{AdamConfig, GradientsParams};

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
}
