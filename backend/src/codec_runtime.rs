//! EnCodec 48 kHz stereo tokenization: `hmmly-audio` cuts the audio into
//! segments, `hmmly-ml`'s encoder turns each into codebook ids, and they are
//! stored as `hmmly-codec-tokens` files.
use crate::{
    audio_decode::decode_to_float_wav,
    codec_training_data::TokenizedItemRef,
    compute::{Backend, Device},
    dataset_ingest::temporary_path,
    digest,
};
use anyhow::{anyhow, Context, Result};
use hmmly_audio::encodec::SAMPLE_RATE;
use hmmly_codec_tokens::{TokenFile, CODEBOOKS, MAX_FRAMES, MAX_HEADER_BYTES};
use hmmly_dataset::{DatasetItem, DatasetManifest};
use hmmly_ml_audio::codec::{EncodecEncoder, SegmentEncoder, Tokenization, INPUT_VERSION};
use serde::Serialize;
use std::cell::OnceCell;
use std::{
    fs,
    io::{BufReader, BufWriter},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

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

/// Write the token file for a float WAV; `hmmly-ml` tokenizes it. The audio is
/// read a second at a time.
fn write_container(input: &Path, output: &Path, encoder: &dyn SegmentEncoder) -> Result<Encoded> {
    let mut reader = hound::WavReader::new(BufReader::new(fs::File::open(input)?))?;
    let wav = reader.spec();
    if wav.sample_format != hound::SampleFormat::Float {
        return Err(anyhow!("Codec input must be a float WAV."));
    }
    let channels = usize::from(wav.channels);
    let mut run = Tokenization::new(encoder, wav.sample_rate, channels)?;
    let mut source = reader.samples::<f32>();
    loop {
        let piece = source
            .by_ref()
            .take(wav.sample_rate as usize * channels)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if piece.is_empty() {
            break;
        }
        pollster::block_on(run.push(&piece, |_| true))?;
    }
    let tokens = pollster::block_on(run.finish(|_| true))?;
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
fn load_encoder() -> Result<EncodecEncoder> {
    let path = std::env::var("ENCODEC_WEIGHTS").map_or_else(
        |_| PathBuf::from("/app/encodec_48khz.safetensors"),
        PathBuf::from,
    );
    let file = fs::File::open(&path)
        .with_context(|| format!("Cannot open the EnCodec weights {}", path.display()))?;
    Ok(EncodecEncoder::load(BufReader::new(file))?)
}

fn tokenize_item(
    root: &Path,
    dataset_id: &str,
    item_id: &str,
    source_digest: &str,
    decoded_path: &Path,
    encoder: &dyn SegmentEncoder,
) -> Result<TokenizedAudioReceipt> {
    let staging = root.join("codec-staging");
    fs::create_dir_all(&staging)?;
    let nonce = WORKER_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = staging.join(format!("encodec-{}-{nonce}.fsc", std::process::id()));

    let encoded = write_container(decoded_path, &temporary, encoder);
    let encoded = match encoded {
        Ok(value) => value,
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
    };

    publish(
        root,
        dataset_id,
        item_id,
        source_digest,
        &temporary,
        encoded,
    )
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

/// The largest token file there is: every frame, and the longest header.
pub const MAX_TOKEN_FILE_BYTES: usize = MAX_HEADER_BYTES + MAX_FRAMES * CODEBOOKS * 2 + 12;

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

/// Ensure every manifest item has stored EnCodec tokens and return references
/// to them. Items tokenized earlier are reused, so tracks can be added to a
/// dataset after training has removed the older source audio.
/// `progress` gets the number of finished items and returns false to stop.
pub fn tokenize_dataset(
    root: &Path,
    manifest: &DatasetManifest,
    (backend, card): (Backend, u32),
    mut progress: impl FnMut(usize) -> bool,
) -> Result<Vec<TokenizedItemRef>> {
    manifest
        .validate()
        .map_err(|error| anyhow!("Invalid dataset manifest: {error}"))?;
    let receipts = receipts_dir(root, &manifest.dataset_id);
    let mut items = Vec::with_capacity(manifest.items.len());
    // Loaded for the first item that has no stored tokens.
    let (host, device) = (OnceCell::new(), OnceCell::new());
    let mut encoder = None;

    for item in &manifest.items {
        if !progress(items.len()) {
            return Err(anyhow!("Cancelled."));
        }
        let digest = item.audio_sha256.to_ascii_lowercase();
        let receipt_path = receipts.join(format!("{}.json", item.item_id));
        if let Some(stored) = stored_tokens(root, &receipt_path, &digest) {
            items.push(TokenizedItemRef {
                item_id: item.item_id.clone(),
                source_sha256: item.audio_sha256.clone(),
                ..stored
            });
            continue;
        }
        let source_path = root.join(format!("objects/{}/{}", &digest[..2], digest));
        if digest::sha256_file(&source_path).ok().as_deref() != Some(digest.as_str()) {
            return Err(anyhow!("Audio for item '{}' is not on the server and it has no stored tokens. Upload the file again.", item.item_id));
        }
        if encoder.is_none() {
            if host.get().is_none() {
                let _ = host.set(load_encoder()?);
            }
            if device.get().is_none() {
                let _ = device.set(Device::open(backend, card)?);
            }
            let (Some(device), Some(host)) = (device.get(), host.get()) else {
                return Err(anyhow!("No encoder."));
            };
            encoder = Some(device.encoder(host)?);
        }
        let encoder = encoder.as_ref().ok_or_else(|| anyhow!("No encoder."))?;
        let staging = root.join("codec-input-staging");
        fs::create_dir_all(&staging)?;
        let nonce = WORKER_COUNTER.fetch_add(1, Ordering::Relaxed);
        let decoded_path = staging.join(format!("decoded-{}-{nonce}.wav", std::process::id()));
        let result = (|| {
            decode_to_float_wav(&source_path, &decoded_path).with_context(|| {
                format!("Codec input decoding failed for item '{}'.", item.item_id)
            })?;
            tokenize_item(
                root,
                &manifest.dataset_id,
                &item.item_id,
                &item.audio_sha256,
                &decoded_path,
                &**encoder,
            )
            .with_context(|| format!("EnCodec tokenization failed for item '{}'.", item.item_id))
        })();
        let _ = fs::remove_file(&decoded_path);
        let receipt = result?;
        items.push(TokenizedItemRef {
            item_id: receipt.item_id,
            source_sha256: receipt.source_sha256,
            token_sha256: receipt.token_sha256,
            token_object_key: receipt.token_object_key,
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
        let input = root.join("mono.wav");
        let wav = hound::WavSpec {
            channels: 1,
            sample_rate: 44_100,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(&input, wav).unwrap();
        for _ in 0..44_100 {
            writer.write_sample(0.25f32).unwrap();
        }
        writer.finalize().unwrap();
        let output = root.join("tokens.fsc");
        let encoded = write_container(&input, &output, &Counting).unwrap();
        // One second, converted to the encoder's 48 kHz.
        assert_eq!(encoded.audio_sample_count, 48_000);
        let tokens = TokenFile::read(fs::File::open(&output).unwrap()).unwrap();
        assert_eq!(tokens.sample_count, 48_000);
        assert_eq!(encoded.segment_count, tokens.segments.len());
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
