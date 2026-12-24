//! Bounded streaming sequence packing for discrete codec token streams.
//!
//! The packer preserves token order and emits fixed-maximum-length chunks.
//! It intentionally does not define BOS/EOS tokens, padding, attention masks,
//! or cross-window concatenation; those belong to a selected codec/model contract.
use anyhow::{anyhow, Result};

pub const DEFAULT_MAX_SEQUENCE_TOKENS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackingSummary {
    pub sequence_count: u64,
    pub token_count: u64,
    pub max_sequence_tokens: usize,
    pub final_sequence_tokens: usize,
}

pub struct SequencePacker {
    max_sequence_tokens: usize,
    current: Vec<u32>,
    sequence_count: u64,
    token_count: u64,
    final_sequence_tokens: usize,
}

impl SequencePacker {
    pub fn new(max_sequence_tokens: usize) -> Result<Self> {
        if max_sequence_tokens == 0 {
            return Err(anyhow!(
                "Maximum sequence token count must be greater than zero."
            ));
        }
        Ok(Self {
            max_sequence_tokens,
            current: Vec::with_capacity(max_sequence_tokens),
            sequence_count: 0,
            token_count: 0,
            final_sequence_tokens: 0,
        })
    }

    /// Append one codec token. Returns a completed chunk at the configured limit.
    pub fn push(&mut self, token: u32) -> Option<Vec<u32>> {
        self.current.push(token);
        self.token_count += 1;
        if self.current.len() == self.max_sequence_tokens {
            self.sequence_count += 1;
            Some(std::mem::take(&mut self.current))
        } else {
            None
        }
    }

    /// Finish the stream and return its final partial chunk, if any.
    pub fn finish(&mut self) -> Option<Vec<u32>> {
        if self.current.is_empty() {
            self.final_sequence_tokens = 0;
            return None;
        }
        self.sequence_count += 1;
        self.final_sequence_tokens = self.current.len();
        Some(std::mem::take(&mut self.current))
    }

    /// Reuse a completed chunk buffer to avoid allocating once per sequence.
    pub fn recycle(&mut self, mut sequence: Vec<u32>) {
        sequence.clear();
        if self.current.is_empty() {
            self.current = sequence;
        }
    }

    pub fn summary(&self) -> PackingSummary {
        PackingSummary {
            sequence_count: self.sequence_count,
            token_count: self.token_count,
            max_sequence_tokens: self.max_sequence_tokens,
            final_sequence_tokens: self.final_sequence_tokens,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_tokens_into_bounded_order_preserving_sequences() {
        let mut packer = SequencePacker::new(3).unwrap();
        let mut chunks = Vec::new();
        for token in 0..8 {
            if let Some(chunk) = packer.push(token) {
                chunks.push(chunk);
            }
        }
        if let Some(chunk) = packer.finish() {
            chunks.push(chunk);
        }
        assert_eq!(chunks, vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7]]);
        assert_eq!(
            packer.summary(),
            PackingSummary {
                sequence_count: 3,
                token_count: 8,
                max_sequence_tokens: 3,
                final_sequence_tokens: 2,
            }
        );
    }

    #[test]
    fn recycled_buffers_preserve_order_without_growing_sequence_count() {
        let mut packer = SequencePacker::new(2).unwrap();
        let mut chunks = Vec::new();
        for token in 0..5 {
            if let Some(chunk) = packer.push(token) {
                chunks.push(chunk.clone());
                packer.recycle(chunk);
            }
        }
        if let Some(chunk) = packer.finish() {
            chunks.push(chunk);
        }
        assert_eq!(chunks, vec![vec![0, 1], vec![2, 3], vec![4]]);
        assert_eq!(packer.summary().sequence_count, 3);
        assert_eq!(packer.summary().token_count, 5);
    }

    #[test]
    fn rejects_zero_length_and_handles_exact_boundaries() {
        assert!(SequencePacker::new(0).is_err());
        let mut packer = SequencePacker::new(2).unwrap();
        assert!(packer.push(10).is_none());
        assert_eq!(packer.push(11).unwrap(), vec![10, 11]);
        assert!(packer.finish().is_none());
        assert_eq!(packer.summary().sequence_count, 1);
        assert_eq!(packer.summary().final_sequence_tokens, 0);
    }
}
