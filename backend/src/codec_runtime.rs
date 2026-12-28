//! EnCodec 48 kHz stereo tokenization: `hmmly-audio` cuts the audio into
//! segments, `hmmly-ml`'s encoder turns each into codebook ids, and they are
//! stored as `hmmly-codec-tokens` files.
use crate::{
    audio_decode::decode_to_pcm,
    codec_training_data::TokenizedItemRef,
    dataset_ingest::{self, temporary_path},
    digest,
};
use anyhow::{anyhow, Context, Result};
use hmmly_audio::{encodec::SAMPLE_RATE, pcm};
use hmmly_codec_tokens::{TokenFile, CODEBOOKS};
use hmmly_dataset::{DatasetItem, DatasetManifest};
use hmmly_ml_audio::codec::{EncodecEncoder, SegmentEncoder, Tokenization, INPUT_VERSION};
use serde::Serialize;
use std::{
    fs,
    io::{BufReader, BufWriter},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
use tokio::sync::RwLock;

static WORKER_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize)]
pub struct TokenizedAudioReceipt {
    pub item_id: String,
    pub source_sha256: String,
    pub preprocessing_version: String,
    pub segment_count: usize,
    pub token_frame_count: u64,
    pub audio_sample_count: u64,
    pub token_sha256: String,
    pub token_object_key: String,
    pub bytes: u64,
}

struct Encoded {
    segment_count: usize,
    token_frame_count: u64,
    audio_sample_count: u64,
}

/// Write the token file for staged audio; `hmmly-ml` tokenizes it. The audio
/// is read piece by piece.
fn write_container(
    input: &Path,
    output: &Path,
    encoder: &dyn SegmentEncoder,
    mut progress: impl FnMut(usize) -> bool,
) -> Result<Encoded> {
    let mut reader = pcm::Reader::new(BufReader::new(fs::File::open(input)?))?;
    let mut run = Tokenization::new(encoder, reader.sample_rate(), reader.channels())?;
    while let Some(piece) = reader.next_chunk()? {
        pollster::block_on(run.push(&piece, &mut progress))?;
    }
    let tokens = pollster::block_on(run.finish(&mut progress))?;
    let mut file = BufWriter::new(fs::File::create_new(output)?);
    tokens.write(&mut file)?;
    file.into_inner()?.sync_all()?;
    Ok(Encoded {
        segment_count: tokens.segments.len(),
        token_frame_count: tokens.segments.iter().map(|s| s.frames.len() as u64).sum(),
        audio_sample_count: tokens.sample_count,
    })
}

/// The device part is the CUDA encoder; the weights are read once on the host.
pub fn load_encoder() -> Result<EncodecEncoder> {
    let path = std::env::var("ENCODEC_WEIGHTS").map_or_else(
        |_| PathBuf::from("/app/encodec_48khz.safetensors"),
        PathBuf::from,
    );
    let file = fs::File::open(&path)
        .with_context(|| format!("Cannot open the EnCodec weights {}", path.display()))?;
    Ok(EncodecEncoder::load(BufReader::new(file))?)
}

/// The tokens of a recording, by its audio: made while it is processed, before
/// any dataset declares it.
pub fn audio_tokens_path(root: &Path, digest: &str) -> PathBuf {
    root.join("audio-tokens")
        .join(INPUT_VERSION)
        .join(format!("{digest}.fsc"))
}

pub fn has_audio_tokens(root: &Path, digest: &str) -> bool {
    audio_tokens_path(root, digest).is_file()
}

/// Tokenize the stored audio `digest`. The dataset lock is held only to keep
/// the result, and only while the audio is still there.
pub fn tokenize_audio(
    root: &Path,
    digest: &str,
    encoder: &dyn SegmentEncoder,
    dataset_lock: &RwLock<()>,
    progress: impl FnMut(usize) -> bool,
) -> Result<()> {
    let source = dataset_ingest::audio_path(root, digest)?;
    let staging = root.join("codec-staging");
    fs::create_dir_all(&staging)?;
    let nonce = WORKER_COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = format!("{}-{nonce}", std::process::id());
    let decoded = staging.join(format!("decoded-{name}.pcm"));
    let temporary = staging.join(format!("encodec-{name}.fsc"));
    let result = (|| {
        decode_to_pcm(&source, &decoded).context("Cannot decode the recording.")?;
        write_container(&decoded, &temporary, encoder, progress)
            .context("EnCodec tokenization failed.")?;
        let destination = audio_tokens_path(root, digest);
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent)?;
        }
        let _guard = dataset_lock.blocking_read();
        dataset_ingest::audio_path(root, digest)?;
        fs::rename(&temporary, &destination)?;
        Ok(())
    })();
    let _ = fs::remove_file(&decoded);
    let _ = fs::remove_file(&temporary);
    result
}

/// Give a dataset item the tokens made from its audio. Whether the item has
/// tokens now.
pub fn adopt_tokens(root: &Path, dataset_id: &str, item: &DatasetItem) -> Result<bool> {
    if has_tokens(root, dataset_id, item) {
        return Ok(true);
    }
    let path = audio_tokens_path(root, &item.audio_sha256.to_ascii_lowercase());
    match fs::read(path) {
        Ok(bytes) => store_tokens(root, dataset_id, item, &bytes).map(|_| true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

/// Move a finished token file to its content-addressed place and describe it.
/// The temporary file is gone afterwards, whatever happens.
fn publish(
    root: &Path,
    dataset_id: &str,
    item_id: &str,
    source_digest: &str,
    temporary: &Path,
    encoded: Encoded,
) -> Result<TokenizedAudioReceipt> {
    let token_digest = match digest::sha256_file(temporary) {
        Ok(value) => value,
        Err(error) => {
            let _ = fs::remove_file(temporary);
            return Err(error);
        }
    };
    let object_key = format!(
        "codec-tokens/{}/encodec-48khz-6kbps-v1/{}/{}.fsc",
        dataset_id,
        &token_digest[..2],
        token_digest
    );
    let destination = root.join(&object_key);
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    if destination.exists() {
        fs::remove_file(temporary)?;
    } else if let Err(error) = fs::rename(temporary, &destination) {
        let _ = fs::remove_file(temporary);
        return Err(error.into());
    }
    let bytes = fs::metadata(&destination)?.len();

    let receipt = TokenizedAudioReceipt {
        item_id: item_id.to_owned(),
        source_sha256: source_digest.to_owned(),
        preprocessing_version: INPUT_VERSION.to_owned(),
        segment_count: encoded.segment_count,
        token_frame_count: encoded.token_frame_count,
        audio_sample_count: encoded.audio_sample_count,
        token_sha256: token_digest,
        token_object_key: object_key,
        bytes,
    };
    write_receipt(root, dataset_id, &receipt)?;
    Ok(receipt)
}

/// Replace an item's receipt at once: two requests may write it, and a reader
/// finds either one whole.
fn write_receipt(root: &Path, dataset_id: &str, receipt: &TokenizedAudioReceipt) -> Result<()> {
    let receipts = receipts_dir(root, dataset_id);
    fs::create_dir_all(&receipts)?;
    let temporary = temporary_path(&receipts);
    let written = fs::write(&temporary, serde_json::to_vec(receipt)?).and_then(|()| {
        fs::rename(
            &temporary,
            receipts.join(format!("{}.json", receipt.item_id)),
        )
    });
    if written.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    Ok(written?)
}

/// The size of the tokens a dataset keeps for an item, if it has some.
pub(crate) fn item_token_bytes(root: &Path, dataset_id: &str, item_id: &str) -> Option<u64> {
    let receipt = receipts_dir(root, dataset_id).join(format!("{item_id}.json"));
    let value: serde_json::Value = serde_json::from_slice(&fs::read(receipt).ok()?).ok()?;
    value.get("bytes")?.as_u64()
}

/// Remove what a dataset keeps of one item: its tokens, receipt and frames.
pub(crate) fn remove_item_tokens(root: &Path, dataset_id: &str, item: &DatasetItem) -> Result<()> {
    let digest = item.audio_sha256.to_ascii_lowercase();
    let receipt = receipts_dir(root, dataset_id).join(format!("{}.json", item.item_id));
    if let Some(stored) = stored_tokens(root, &receipt, &digest) {
        dataset_ingest::remove_file_if_present(&root.join(stored.token_object_key))?;
    }
    dataset_ingest::remove_file_if_present(&receipt)?;
    let folder = root.join("codec-tokens").join(dataset_id);
    if folder.is_dir() {
        for entry in fs::read_dir(folder)? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().starts_with("frames-") {
                dataset_ingest::remove_file_if_present(
                    &entry.path().join(format!("{digest}.f32")),
                )?;
            }
        }
    }
    Ok(())
}

/// The most bytes a token file of audio this long takes: its frames at the
/// codec's configured frame rate, and a header entry for each segment.
pub fn token_file_bound(duration_ms: u64) -> usize {
    let seconds = usize::try_from(duration_ms / 1000 + 2).unwrap_or(usize::MAX);
    seconds
        .saturating_mul(2 * hmmly_ml_audio::config::FRAME_RATE as usize * CODEBOOKS * 2 + 128)
        .saturating_add(4096)
}

fn receipts_dir(root: &Path, dataset_id: &str) -> PathBuf {
    root.join("codec-tokens").join(dataset_id).join("receipts")
}

/// Keep a token file made elsewhere for the manifest item it belongs to, where
/// training finds it. It is read whole first, and its length has to be that of
/// the item.
pub fn store_tokens(
    root: &Path,
    dataset_id: &str,
    item: &DatasetItem,
    bytes: &[u8],
) -> Result<TokenizedAudioReceipt> {
    let file = TokenFile::read(bytes)?;
    let milliseconds = file.sample_count / u64::from(SAMPLE_RATE / 1000);
    if milliseconds.abs_diff(item.duration_ms) > 100 {
        return Err(anyhow!(
            "The tokens are for {milliseconds} ms of audio, the manifest declares {} ms.",
            item.duration_ms
        ));
    }
    let staging = root.join("codec-staging");
    fs::create_dir_all(&staging)?;
    let nonce = WORKER_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = staging.join(format!("upload-{}-{nonce}.fsc", std::process::id()));
    if let Err(error) = fs::write(&temporary, bytes) {
        let _ = fs::remove_file(&temporary);
        return Err(error.into());
    }
    let encoded = Encoded {
        segment_count: file.segments.len(),
        token_frame_count: file.segments.iter().map(|s| s.frames.len() as u64).sum(),
        audio_sample_count: file.sample_count,
    };
    publish(
        root,
        dataset_id,
        &item.item_id,
        &item.audio_sha256,
        &temporary,
        encoded,
    )
}

/// Whether training would find usable tokens for `item`.
pub fn has_tokens(root: &Path, dataset_id: &str, item: &DatasetItem) -> bool {
    let receipt = receipts_dir(root, dataset_id).join(format!("{}.json", item.item_id));
    stored_tokens(root, &receipt, &item.audio_sha256.to_ascii_lowercase()).is_some()
}

/// The stored tokens of every manifest item. Items given theirs earlier keep
/// them, so tracks can be added to a dataset after training has removed the
/// older source audio. `progress` gets the number of finished items and returns
/// false to stop.
pub fn dataset_tokens(
    root: &Path,
    manifest: &DatasetManifest,
    mut progress: impl FnMut(usize) -> bool,
) -> Result<Vec<TokenizedItemRef>> {
    manifest
        .validate()
        .map_err(|error| anyhow!("Invalid dataset manifest: {error}"))?;
    let receipts = receipts_dir(root, &manifest.dataset_id);
    let mut items = Vec::with_capacity(manifest.items.len());
    for item in &manifest.items {
        if !progress(items.len()) {
            return Err(anyhow!("Cancelled."));
        }
        let digest = item.audio_sha256.to_ascii_lowercase();
        let receipt_path = receipts.join(format!("{}.json", item.item_id));
        adopt_tokens(root, &manifest.dataset_id, item)?;
        let Some(stored) = stored_tokens(root, &receipt_path, &digest) else {
            return Err(anyhow!(
                "Item '{}' is not processed. Press Process under Libraries → Recordings.",
                item.item_id
            ));
        };
        items.push(TokenizedItemRef {
            item_id: item.item_id.clone(),
            source_sha256: item.audio_sha256.clone(),
            ..stored
        });
    }
    progress(items.len());
    Ok(items)
}

/// Tokens kept from an earlier run, if they were made from this source with the
/// current preprocessing and are still intact.
fn stored_tokens(root: &Path, receipt: &Path, source_digest: &str) -> Option<TokenizedItemRef> {
    #[derive(serde::Deserialize)]
    struct StoredReceipt {
        preprocessing_version: String,
        #[serde(flatten)]
        item: TokenizedItemRef,
    }
    let receipt: StoredReceipt = serde_json::from_slice(&fs::read(receipt).ok()?).ok()?;
    if receipt.preprocessing_version != INPUT_VERSION {
        return None;
    }
    let stored = receipt.item;
    let intact = stored.source_sha256.eq_ignore_ascii_case(source_digest)
        && digest::sha256_file(&root.join(&stored.token_object_key)).ok()? == stored.token_sha256;
    intact.then_some(stored)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hmmly_audio::Planar;
    use hmmly_compute::ComputeError;
    use hmmly_ml_audio::{codec::DeviceCodecError, model::Frame};

    /// One frame for every 320 samples, numbered within its segment.
    struct Counting;

    #[async_trait::async_trait(?Send)]
    impl SegmentEncoder for Counting {
        async fn encode_segment(
            &self,
            audio: &Planar,
        ) -> std::result::Result<Vec<Frame>, DeviceCodecError<ComputeError>> {
            Ok((0..audio.frames().div_ceil(320))
                .map(|i| [i as u16, 1, 2, 3])
                .collect())
        }
    }

    #[test]
    fn a_wav_becomes_a_token_file() {
        let root = std::env::temp_dir().join(format!("token-container-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let input = root.join("mono.pcm");
        let mut bytes = pcm::header(44_100, 1, 44_100).unwrap().to_vec();
        bytes.extend(pcm::interleave(&[&[0.25f32; 44_100]]).unwrap());
        fs::write(&input, bytes).unwrap();
        let output = root.join("tokens.fsc");
        let encoded = write_container(&input, &output, &Counting, |_| true).unwrap();
        // One second, converted to the encoder's 48 kHz.
        assert_eq!(encoded.audio_sample_count, 48_000);
        let tokens = TokenFile::read(fs::File::open(&output).unwrap()).unwrap();
        assert_eq!(tokens.sample_count, 48_000);
        assert_eq!(encoded.segment_count, tokens.segments.len());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn training_takes_only_tokens_made_during_processing() {
        let root = std::env::temp_dir().join(format!("audio-tokens-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let mut bytes = pcm::header(48_000, 1, 48_000).unwrap().to_vec();
        bytes.extend(pcm::interleave(&[&[0.25f32; 48_000]]).unwrap());
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("upload"), &bytes).unwrap();
        let digest = digest::sha256_file(&root.join("upload")).unwrap();
        let objects = root.join("objects").join(&digest[..2]);
        fs::create_dir_all(&objects).unwrap();
        fs::rename(root.join("upload"), objects.join(&digest)).unwrap();
        let manifest: DatasetManifest = serde_json::from_value(serde_json::json!({
            "manifest_version": 1, "dataset_id": "d", "description": "test",
            "items": [{"item_id": "i", "audio_sha256": digest, "duration_ms": 1000,
                "sample_rate": 48000, "channels": 1, "split": "train",
                "provenance": "test", "rights_basis": "test"}],
        }))
        .unwrap();
        let refused = dataset_tokens(&root, &manifest, |_| true).unwrap_err();
        assert!(refused.to_string().contains("not processed"), "{refused}");

        tokenize_audio(&root, &digest, &Counting, &RwLock::new(()), |_| true).unwrap();
        assert!(has_audio_tokens(&root, &digest));
        assert_eq!(dataset_tokens(&root, &manifest, |_| true).unwrap().len(), 1);
        // The dataset keeps its own when the audio and its tokens are gone.
        fs::remove_file(audio_tokens_path(&root, &digest)).unwrap();
        assert_eq!(dataset_tokens(&root, &manifest, |_| true).unwrap().len(), 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn tokens_of_another_preprocessing_version_are_not_reused() {
        let root = std::env::temp_dir().join(format!("stored-tokens-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("tokens.fsc"), b"tokens").unwrap();
        let token_digest = digest::sha256_file(&root.join("tokens.fsc")).unwrap();
        let receipt = root.join("item.json");
        let write = |version: Option<&str>| {
            let mut value = serde_json::json!({"item_id": "item", "source_sha256": "a",
                "token_sha256": token_digest, "token_object_key": "tokens.fsc"});
            if let Some(version) = version {
                value["preprocessing_version"] = version.into();
            }
            fs::write(&receipt, value.to_string()).unwrap();
        };
        write(Some(INPUT_VERSION));
        assert!(stored_tokens(&root, &receipt, "a").is_some());
        for stale in [None, Some("older")] {
            write(stale);
            assert!(stored_tokens(&root, &receipt, "a").is_none());
        }
        fs::remove_dir_all(root).unwrap();
    }
}
