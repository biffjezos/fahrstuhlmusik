//! From a model's frames to joined pieces of audio. The server and the browser
//! both generate through this, each on its own engine.
pub mod models;
pub mod spectral;
pub mod training;

use anyhow::{Error, Result};
use hmmly_audio::{encodec::Joiner, wav, Planar};
use hmmly_ml_audio::{
    codec::SEGMENT_FRAMES,
    config::CODEBOOKS,
    generate::{generate, Engine, GenerateOptions},
    model::Frame,
};
use serde::Serialize;
use std::{ops::ControlFlow, sync::atomic::AtomicBool, time::Duration};

/// Interleaved samples as one list for each channel.
pub fn split_channels(interleaved: &[f32], channels: usize) -> Vec<Vec<f32>> {
    (0..channels)
        .map(|channel| {
            interleaved
                .iter()
                .skip(channel)
                .step_by(channels)
                .copied()
                .collect()
        })
        .collect()
}

/// Sample rate of the audio the decoder makes.
pub const SAMPLE_RATE: u32 = hmmly_audio::encodec::SAMPLE_RATE;
/// Frame rate is fixed by the selected EnCodec model and its encoder.
pub const CODEC_FRAME_RATE: u32 = hmmly_ml_audio::config::FRAME_RATE;

/// The publisher's EnCodec weights; `hmmly-ml` accepts only this file. The
/// server image (`backend/Dockerfile`) downloads the same one.
pub const CODEC_URL: &str =
    "https://huggingface.co/facebook/encodec_48khz/resolve/main/model.safetensors";

/// How far a song is and how fast it is being made.
#[derive(Serialize)]
pub struct Report {
    pub frames: usize,
    /// Audio made so far.
    pub seconds: f64,
    pub elapsed_seconds: f64,
    pub tokens_per_second: Option<f64>,
    pub realtime_factor: Option<f64>,
}

impl Report {
    /// `waited` is the part of `elapsed` spent waiting for the listener; the
    /// speed leaves it out.
    #[must_use]
    pub fn new(frames: usize, samples: u64, elapsed: Duration, waited: Duration) -> Self {
        let seconds = samples as f64 / f64::from(SAMPLE_RATE);
        let busy = elapsed.saturating_sub(waited).as_secs_f64();
        let rate = |amount: f64| (frames > 0 && busy > 0.0).then_some(amount / busy);
        Self {
            frames,
            seconds,
            elapsed_seconds: elapsed.as_secs_f64(),
            tokens_per_second: rate((frames * CODEBOOKS) as f64),
            realtime_factor: rate(seconds),
        }
    }
}

/// The decoder's two channels as audio.
pub fn stereo([left, right]: [Vec<f32>; 2]) -> Result<Planar> {
    Ok(Planar::from_channels(vec![left, right])?)
}

/// The most frequent tokens to sample from, when the client names none.
pub const DEFAULT_TOP_K: usize = 250;

/// A Spectral model's mono audio as a 16-bit WAV file.
pub fn spectral_wav(samples: Vec<f32>) -> Result<Vec<u8>> {
    let audio = Planar::from_channels(vec![samples])?;
    let mut bytes = Vec::new();
    wav::write(
        &mut bytes,
        &audio,
        hmmly_ml_audio::spectral::SAMPLE_RATE,
        wav::SampleFormat::Pcm16,
    )?;
    Ok(bytes)
}

/// A piece as a 16-bit WAV file.
pub fn wav_bytes(audio: &Planar) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    wav::write(&mut bytes, audio, SAMPLE_RATE, wav::SampleFormat::Pcm16)?;
    Ok(bytes)
}

/// Run the model on `engine` and hand each decoded piece to `play`, with the
/// number of frames made so far. Stops early once `stop` says so or `play`
/// breaks.
pub async fn render(
    engine: &mut impl Engine,
    decode: impl AsyncFn(&[Frame]) -> Result<Planar>,
    options: GenerateOptions,
    stop: impl Fn() -> bool,
    mut play: impl FnMut(&Planar, usize) -> Result<ControlFlow<()>>,
) -> Result<()> {
    let mut joiner = Joiner::new(engine.model().decode_scale())?;
    let mut waiting: Vec<Frame> = Vec::new();
    let mut made = 0;
    let mut failure: Option<Error> = None;
    let cancel = AtomicBool::new(false);
    generate(engine, options, &cancel, async |frames| {
        waiting.extend_from_slice(frames);
        let step: Result<ControlFlow<()>> = async {
            while waiting.len() >= SEGMENT_FRAMES && !stop() {
                let segment: Vec<Frame> = waiting.drain(..SEGMENT_FRAMES).collect();
                let audio = joiner.push(&decode(&segment).await?)?;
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
        }
        .await;
        step.unwrap_or_else(|error| {
            failure = Some(error);
            ControlFlow::Break(())
        })
    })
    .await?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use hmmly_ml_audio::codec::WEIGHTS_SHA256;

    #[test]
    fn the_server_image_downloads_the_same_weights() {
        let image = include_str!("../../../backend/Dockerfile");
        assert!(image.contains(CODEC_URL) && image.contains(WEIGHTS_SHA256));
    }

    #[test]
    fn the_server_image_uses_the_pinned_compiler() {
        let channel = include_str!("../../../rust-toolchain.toml")
            .lines()
            .find_map(|line| line.strip_prefix("channel = "))
            .map(|value| value.trim_matches('"'));
        let image = include_str!("../../../backend/Dockerfile");
        assert!(channel.is_some_and(|version| image.contains(&format!("rust:{version}-"))));
    }

    #[test]
    fn speed_leaves_the_waiting_out() {
        let second = Duration::from_secs(1);
        let report = Report::new(
            CODEC_FRAME_RATE as usize,
            u64::from(SAMPLE_RATE),
            3 * second,
            second,
        );
        assert_eq!(report.seconds, 1.0);
        assert_eq!(report.tokens_per_second, Some(300.0));
        assert_eq!(report.realtime_factor, Some(0.5));
    }
}
