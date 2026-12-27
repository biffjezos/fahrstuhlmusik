//! The Spectral model's prepared data: the frames of a recording, made while it
//! is processed, on the server or in the browser, by the same function of
//! `hmmly-audio`. A file holds one frame after the other, as little-endian
//! `f32`.
use crate::{audio_decode::decode_to_pcm, dataset_ingest};
use anyhow::{anyhow, Context, Result};
use fahrstuhlmusik_song::spectral::{frames_of_pcm, preprocessing};
use hmmly_dataset::DatasetItem;
use hmmly_ml_audio::spectral::Preprocessing;
use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
use tokio::sync::RwLock;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn file(digest: &str) -> String {
    format!("{digest}.f32")
}

/// Where the frames made from stored audio are kept, one folder per window.
pub(crate) fn audio_root(root: &Path) -> PathBuf {
    root.join("audio-frames")
}

pub(crate) fn audio_path(root: &Path, fft_size: u32, digest: &str) -> PathBuf {
    audio_root(root)
        .join(fft_size.to_string())
        .join(file(digest))
}

/// Where a dataset keeps the frames of a recording, beside its tokens and
/// deleted with them.
pub(crate) fn dataset_path(
    root: &Path,
    dataset_id: &str,
    fft_size: u32,
    item: &DatasetItem,
) -> PathBuf {
    root.join("codec-tokens")
        .join(dataset_id)
        .join(format!("frames-{fft_size}"))
        .join(file(&item.audio_sha256.to_ascii_lowercase()))
}

/// Writes beside `destination` and moves the result there, so that a reader
/// finds it whole or not at all.
fn put(destination: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let parent = destination.parent().context("A file without a folder.")?;
    fs::create_dir_all(parent)?;
    let nonce = COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = parent.join(format!(".{}-{nonce}", std::process::id()));
    let written = write(&temporary).and_then(|()| Ok(fs::rename(&temporary, destination)?));
    let _ = fs::remove_file(&temporary);
    written
}

/// Make the frames of the stored audio `digest`. `progress` gets the seconds
/// done and returns false to stop.
pub(crate) fn make(
    root: &Path,
    digest: &str,
    fft_size: u32,
    dataset_lock: &RwLock<()>,
    mut progress: impl FnMut(usize) -> bool,
) -> Result<()> {
    let preprocessing = preprocessing(fft_size)?;
    let source = dataset_ingest::audio_path(root, digest)?;
    let staging = root.join("codec-staging");
    fs::create_dir_all(&staging)?;
    let nonce = COUNTER.fetch_add(1, Ordering::Relaxed);
    let decoded = staging.join(format!("frames-{}-{nonce}.pcm", std::process::id()));
    let result = put(&audio_path(root, fft_size, digest), |temporary| {
        decode_to_pcm(&source, &decoded).context("Cannot decode the recording.")?;
        let mut out = BufWriter::new(File::create(temporary)?);
        frames_of_pcm(
            BufReader::new(File::open(&decoded)?),
            &preprocessing,
            |bytes| Ok(out.write_all(bytes)?),
            &mut progress,
        )?;
        out.flush()?;
        // The audio may have been removed meanwhile; then nothing is kept.
        let _guard = dataset_lock.blocking_read();
        dataset_ingest::audio_path(root, digest)?;
        Ok(())
    });
    let _ = fs::remove_file(&decoded);
    result
}

/// Give a dataset item the frames made from its audio. Whether it has them now.
pub(crate) fn adopt(
    root: &Path,
    dataset_id: &str,
    fft_size: u32,
    item: &DatasetItem,
) -> Result<bool> {
    let destination = dataset_path(root, dataset_id, fft_size, item);
    if destination.is_file() {
        return Ok(true);
    }
    let made = audio_path(root, fft_size, &item.audio_sha256.to_ascii_lowercase());
    if !made.is_file() {
        return Ok(false);
    }
    put(&destination, |temporary| {
        fs::copy(&made, temporary)?;
        Ok(())
    })?;
    Ok(true)
}

/// The most bytes the frames of audio this long take.
pub(crate) fn upload_bound(duration_ms: u64, preprocessing: &Preprocessing) -> Result<usize> {
    let samples = (duration_ms + 1000).saturating_mul(u64::from(preprocessing.sample_rate)) / 1000;
    let frames = samples / u64::from(preprocessing.hop_size) + 1;
    usize::try_from(frames)
        .ok()
        .and_then(|frames| frames.checked_mul(preprocessing.bins().ok()? * 4))
        .context("The recording is too long.")
}

/// Keep frames made elsewhere for the manifest item they belong to.
pub(crate) fn store(
    root: &Path,
    dataset_id: &str,
    fft_size: u32,
    item: &DatasetItem,
    bytes: &[u8],
) -> Result<()> {
    let preprocessing = preprocessing(fft_size)?;
    let frame = preprocessing.bins()? * 4;
    let (values, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty()
        || !bytes.len().is_multiple_of(frame)
        || !values.iter().all(|v| f32::from_le_bytes(*v).is_finite())
    {
        return Err(anyhow!("These are not frames of this window."));
    }
    let frames = (bytes.len() / frame) as u64;
    let milliseconds = (frames.saturating_mul(u64::from(preprocessing.hop_size))
        + u64::from(preprocessing.fft_size - preprocessing.hop_size))
        * 1000
        / u64::from(preprocessing.sample_rate);
    if milliseconds.abs_diff(item.duration_ms) > 200 {
        return Err(anyhow!(
            "The frames are for {milliseconds} ms of audio, the manifest declares {} ms.",
            item.duration_ms
        ));
    }
    put(
        &dataset_path(root, dataset_id, fft_size, item),
        |temporary| Ok(fs::write(temporary, bytes)?),
    )
}
