//! EnCodec 48 kHz stereo tokenization: `hmmly-audio` cuts the audio into
//! segments, `hmmly-ml`'s encoder turns each into codebook ids, and they are
//! stored as `hmmly-codec-tokens` files.
use crate::{
    audio_decode::decode_to_float_wav,
    audio_preprocess,
    codec_training_data::TokenizedItemRef,
    compute::{Backend, Device},
};
use anyhow::{anyhow, Context, Result};
use hmmly_audio::{
    encodec::{self, Framer, InputConverter},
    Planar,
};
use hmmly_codec_tokens::{Segment, TokenFile};
use hmmly_dataset::DatasetManifest;
use hmmly_ml_audio::{
    codec::{EncodecEncoder, SegmentEncoder},
    model::Frame,
};
use serde::Serialize;
use std::cell::OnceCell;
use std::{
    fs,
    io::{BufReader, BufWriter},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static WORKER_COUNTER: AtomicU64 = AtomicU64::new(0);
/// Change this whenever the audio given to the encoder would differ: tokens
/// stored under another version are not reused.
const CODEC_INPUT_VERSION: &str = "stereo-48000-hmmly-v2";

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

/// Write the token file for a float WAV, which `InputConverter` turns into the
/// encoder's 48 kHz stereo. The audio is read a second at a time.
fn write_container(
    input: &Path,
    output: &Path,
    encode: &impl Fn(&Planar) -> Result<Vec<Frame>>,
) -> Result<Encoded> {
    let mut reader = hound::WavReader::new(BufReader::new(fs::File::open(input)?))?;
    let wav = reader.spec();
    if wav.sample_format != hound::SampleFormat::Float {
        return Err(anyhow!("Codec input must be a float WAV."));
    }
    let channels = usize::from(wav.channels);
    let mut converter = InputConverter::new(wav.sample_rate, channels)?;
    let mut tokens = TokenFile {
        sample_count: 0,
        segments: Vec::new(),
    };
    let mut add = |segment: encodec::Frame| -> Result<()> {
        tokens.segments.push(Segment {
            scale: f64::from(segment.scale),
            frames: encode(&segment.samples)?,
        });
        Ok(())
    };
    let mut framer = Framer::new();
    let mut samples = 0u64;
    let mut push = |audio: Planar, add: &mut dyn FnMut(encodec::Frame) -> Result<()>| {
        samples += audio.frames() as u64;
        framer.push(&audio)?.into_iter().try_for_each(add)
    };
    let mut source = reader.samples::<f32>();
    loop {
        let piece = source
            .by_ref()
            .take(encodec::SEGMENT * channels)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if piece.is_empty() {
            break;
        }
        push(converter.push_interleaved(&piece)?, &mut add)?;
    }
    push(converter.finish()?, &mut add)?;
    for segment in framer.finish() {
        add(segment)?;
    }
    tokens.sample_count = samples;
    let mut file = BufWriter::new(fs::File::create_new(output)?);
    tokens.write(&mut file)?;
    file.into_inner()?.sync_all()?;
    Ok(Encoded {
        segment_count: tokens.segments.len(),
        token_frame_count: tokens.segments.iter().map(|s| s.frames.len() as u64).sum(),
        audio_sample_count: samples,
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

    let encoded = write_container(decoded_path, &temporary, &|audio| {
        Ok(pollster::block_on(encoder.encode_segment(audio))?)
    });
    let encoded = match encoded {
        Ok(value) => value,
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
    };

    let token_digest = match audio_preprocess::sha256_file(&temporary) {
        Ok(value) => value,
        Err(error) => {
            let _ = fs::remove_file(&temporary);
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
        fs::remove_file(&temporary)?;
    } else if let Err(error) = fs::rename(&temporary, &destination) {
        let _ = fs::remove_file(&temporary);
        return Err(error.into());
    }
    let bytes = fs::metadata(&destination)?.len();

    Ok(TokenizedAudioReceipt {
        item_id: item_id.to_owned(),
        source_sha256: source_digest.to_owned(),
        preprocessing_version: CODEC_INPUT_VERSION.to_owned(),
        segment_count: encoded.segment_count,
        token_frame_count: encoded.token_frame_count,
        audio_sample_count: encoded.audio_sample_count,
        token_sha256: token_digest,
        token_object_key: object_key,
        bytes,
    })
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
    let receipts = root
        .join("codec-tokens")
        .join(&manifest.dataset_id)
        .join("receipts");
    fs::create_dir_all(&receipts)?;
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
        if audio_preprocess::sha256_file(&source_path).ok().as_deref() != Some(digest.as_str()) {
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
        fs::write(&receipt_path, serde_json::to_vec(&receipt)?)?;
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
    if receipt.preprocessing_version != CODEC_INPUT_VERSION {
        return None;
    }
    let stored = receipt.item;
    let intact = stored.source_sha256.eq_ignore_ascii_case(source_digest)
        && audio_preprocess::sha256_file(&root.join(&stored.token_object_key)).ok()?
            == stored.token_sha256;
    intact.then_some(stored)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn other_audio_reaches_the_encoder_as_48_khz_stereo() {
        let root = std::env::temp_dir().join(format!("token-input-{}", std::process::id()));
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
        let encoded = write_container(&input, &root.join("tokens.fsc"), &|audio| {
            Ok(vec![[0; 4]; audio.frames().div_ceil(320)])
        })
        .unwrap();
        assert_eq!(encoded.audio_sample_count, 48_000);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_token_container_reads_back() {
        let root = std::env::temp_dir().join(format!("token-container-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let input = root.join("input.wav");
        let wav = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(&input, wav).unwrap();
        for _ in 0..2 * 50_000 {
            writer.write_sample(0.25f32).unwrap();
        }
        writer.finalize().unwrap();
        let output = root.join("tokens.fsc");
        let encoded = write_container(&input, &output, &|audio| {
            Ok((0..audio.frames().div_ceil(320))
                .map(|i| [i as u16, 1, 2, 3])
                .collect())
        })
        .unwrap();
        // A full segment, and the rest from one stride on.
        assert_eq!(
            (encoded.segment_count, encoded.audio_sample_count),
            (2, 50_000)
        );
        assert_eq!(encoded.token_frame_count, 150 + 8);
        let tokens = TokenFile::read(fs::File::open(&output).unwrap()).unwrap();
        let segments: Vec<_> = tokens.segments.into_iter().map(|s| s.frames).collect();
        assert_eq!(segments.iter().map(Vec::len).collect::<Vec<_>>(), [150, 8]);
        assert_eq!(segments[1][7], [7, 1, 2, 3]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn tokens_of_another_preprocessing_version_are_not_reused() {
        let root = std::env::temp_dir().join(format!("stored-tokens-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("tokens.fsc"), b"tokens").unwrap();
        let token_digest = audio_preprocess::sha256_file(&root.join("tokens.fsc")).unwrap();
        let receipt = root.join("item.json");
        let write = |version: Option<&str>| {
            let mut value = serde_json::json!({"item_id": "item", "source_sha256": "a",
                "token_sha256": token_digest, "token_object_key": "tokens.fsc"});
            if let Some(version) = version {
                value["preprocessing_version"] = version.into();
            }
            fs::write(&receipt, value.to_string()).unwrap();
        };
        write(Some(CODEC_INPUT_VERSION));
        assert!(stored_tokens(&root, &receipt, "a").is_some());
        for stale in [None, Some("older")] {
            write(stale);
            assert!(stored_tokens(&root, &receipt, "a").is_none());
        }
        fs::remove_dir_all(root).unwrap();
    }
}
