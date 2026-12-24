//! From a model's frames to joined pieces of audio. The server and the browser
//! both generate through this, each on its own engine.
use anyhow::{Error, Result};
use hmmly_audio::{encodec::Joiner, wav, Planar};
use hmmly_ml_audio::{
    codec::SEGMENT_FRAMES,
    generate::{generate, Engine, GenerateOptions},
    model::Frame,
};
use std::{ops::ControlFlow, sync::atomic::AtomicBool};

/// Sample rate of the audio the decoder makes.
pub const SAMPLE_RATE: u32 = 48_000;

/// The most frequent tokens to sample from, when the client names none.
pub const DEFAULT_TOP_K: usize = 250;

/// A piece as a 16-bit WAV file.
pub fn wav_bytes(audio: &Planar) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    wav::write(&mut bytes, audio, SAMPLE_RATE, wav::SampleFormat::Pcm16)?;
    Ok(bytes)
}

/// Run the model on `engine` and hand each decoded piece to `play`, with the
/// number of frames made so far. Stops early once `stop` says so or `play`
/// breaks.
pub fn render(
    engine: &mut impl Engine,
    decode: impl Fn(&[Frame]) -> Result<Planar>,
    options: GenerateOptions,
    stop: impl Fn() -> bool,
    mut play: impl FnMut(&Planar, usize) -> Result<ControlFlow<()>>,
) -> Result<()> {
    let mut joiner = Joiner::new(engine.model().decode_scale())?;
    let mut waiting: Vec<Frame> = Vec::new();
    let mut made = 0;
    let mut failure: Option<Error> = None;
    let cancel = AtomicBool::new(false);
    generate(engine, options, &cancel, |frames| {
        waiting.extend_from_slice(frames);
        let step = (|| -> Result<ControlFlow<()>> {
            while waiting.len() >= SEGMENT_FRAMES && !stop() {
                let segment: Vec<Frame> = waiting.drain(..SEGMENT_FRAMES).collect();
                let audio = joiner.push(&decode(&segment)?)?;
                made += SEGMENT_FRAMES;
                if play(&audio, made)?.is_break() {
                    return Ok(ControlFlow::Break(()));
                }
            }
            Ok(if stop() {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        })();
        step.unwrap_or_else(|error| {
            failure = Some(error);
            ControlFlow::Break(())
        })
    })?;
    if let Some(error) = failure {
        return Err(error);
    }
    let tail = joiner.finish()?;
    if tail.frames() > 0 {
        // Nothing follows, so whether to go on no longer matters.
        let _ = play(&tail, made)?;
    }
    Ok(())
}
