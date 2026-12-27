//! A token file as the Transformer trainer's examples.
use anyhow::Result;
use hmmly_codec_tokens::{chunks, SpecialTokens, TokenFile};
use hmmly_ml_audio::{
    model::{BOS, EOS},
    train::Example,
};

/// Fills a batch; chunks contain none.
pub const PAD: u16 = 1026;

/// The model's ids for what is not audio.
#[must_use]
pub fn special_tokens() -> SpecialTokens {
    SpecialTokens {
        bos: BOS,
        eos: EOS,
        pad: PAD,
        vocabulary_size: u32::from(PAD) + 1,
    }
}

/// The chunks of one recording's token file, and the scales its segments are
/// decoded with.
pub fn examples(item_id: &str, file: &[u8]) -> Result<(Vec<Example>, Vec<f32>)> {
    let file = TokenFile::read(file)?;
    let mut examples = Vec::new();
    let mut scales = Vec::new();
    for chunk in chunks(&file, special_tokens())? {
        scales.extend(chunk.segment_scales.iter().map(|&scale| scale as f32));
        examples.push(Example {
            item_id: item_id.to_owned(),
            chunk_index: u32::try_from(chunk.index)?,
            input: chunk.input_ids,
            labels: chunk.labels,
            mask: chunk
                .loss_mask
                .iter()
                .map(|&counted| counted != 0)
                .collect(),
        });
    }
    Ok((examples, scales))
}
