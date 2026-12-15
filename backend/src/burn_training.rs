//! Burn-native trainable Full-Song Transformer components.
//!
//! The module mirrors the reference architecture at the tensor-graph level:
//! four codebook embedding tables, pre-norm causal attention with rotary
//! positions, SwiGLU feed-forward layers, and four independent vocabulary
//! heads. Safetensors v1 parameter import and optimizer-state persistence are
//! intentionally separate follow-up work; this model currently initializes
//! its own trainable parameters.

use burn::{
    module::{Module, Param},
    nn::{
        loss::CrossEntropyLoss,
        Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig,
        RotaryEncoding, RotaryEncodingConfig,
    },
    tensor::{
        activation::silu,
        module::attention,
        ops::AttentionModuleOptions,
        Device, Int, Tensor,
    },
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
        for book in 1..4 {
            embedded = embedded + self.embeddings[book].forward(input_ids[book].clone());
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
    use burn::optim::{AdamConfig, GradientsParams};

    fn tiny_inputs(device: &Device) -> [Tensor<2, Int>; 4] {
        [
            Tensor::<2, Int>::from_data([[1i32, 2, 3]], device),
            Tensor::<2, Int>::from_data([[4i32, 5, 6]], device),
            Tensor::<2, Int>::from_data([[7i32, 8, 9]], device),
            Tensor::<2, Int>::from_data([[10i32, 11, 12]], device),
        ]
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
