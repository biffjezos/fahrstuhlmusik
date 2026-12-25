//! EnCodec 48 kHz stereo tokenization: `hmmly-audio` cuts the audio into
//! segments, `hmmly-ml`'s encoder turns each into codebook ids, and they are
//! stored in the app's FSCODEC1 token container.
use crate::{
    audio_decode::decode_to_float_wav, audio_preprocess, codec_training_data::TokenizedItemRef,
    dataset_manifest::DatasetManifest,
};
use anyhow::{anyhow, Context, Result};
use hmmly_audio::{
    encodec::{Frame as Segment, Framer},
    Planar,
};
use hmmly_compute_cuda::CudaRuntime;
use hmmly_ml_audio::{codec::EncodecEncoder, model::Frame};
use hmmly_ml_audio_cuda::{CudaEncodecEncoder, Matmul};
use serde::Serialize;
use std::cell::OnceCell;
use std::{
    fs,
    io::{BufReader, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static WORKER_COUNTER: AtomicU64 = AtomicU64::new(0);

pub const CODEC_ID: &str = "facebook/encodec_48khz";
pub const CODEC_FORMAT_VERSION: u32 = 1;
pub const TARGET_BANDWIDTH_KBPS: f32 = 6.0;
pub const CODEC_SAMPLE_RATE: u32 = 48_000;
pub const CODEC_CHANNELS: u16 = 2;
pub const CODEBOOK_SIZE: u32 = 1_024;
pub const CODEBOOK_COUNT: u16 = 4;
pub const CODE_FRAME_RATE: u32 = 150;
pub const CODEC_PACKAGE: &str = "hmmly-ml";

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct CodecSpec {
    pub codec_id: &'static str,
    pub format_version: u32,
    pub package: &'static str,
    pub sample_rate: u32,
    pub channels: u16,
    pub target_bandwidth_kbps: f32,
    pub codebook_size: u32,
    pub codebook_count: u16,
    pub frame_rate: u32,
    pub segment_seconds: f32,
    pub overlap_fraction: f32,
    pub normalization: &'static str,
}

impl Default for CodecSpec {
    fn default() -> Self {
        Self {
            codec_id: CODEC_ID,
            format_version: CODEC_FORMAT_VERSION,
            package: CODEC_PACKAGE,
            sample_rate: CODEC_SAMPLE_RATE,
            channels: CODEC_CHANNELS,
            target_bandwidth_kbps: TARGET_BANDWIDTH_KBPS,
            codebook_size: CODEBOOK_SIZE,
            codebook_count: CODEBOOK_COUNT,
            frame_rate: CODE_FRAME_RATE,
            segment_seconds: 1.0,
            overlap_fraction: 0.01,
            normalization: "per-segment-rms-scale",
        }
    }
}

impl CodecSpec {
    pub fn validate(&self) -> Result<()> {
        if self.codec_id != CODEC_ID
            || self.format_version != CODEC_FORMAT_VERSION
            || self.package != CODEC_PACKAGE
            || self.sample_rate != CODEC_SAMPLE_RATE
            || self.channels != CODEC_CHANNELS
            || self.target_bandwidth_kbps != TARGET_BANDWIDTH_KBPS
            || self.codebook_size != CODEBOOK_SIZE
            || self.codebook_count != CODEBOOK_COUNT
            || self.frame_rate != CODE_FRAME_RATE
            || self.segment_seconds != 1.0
            || self.overlap_fraction != 0.01
            || self.normalization != "per-segment-rms-scale"
        {
            return Err(anyhow!("Unsupported EnCodec configuration; token artifacts require the pinned 48 kHz stereo 6 kbps format."));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenizedAudioReceipt {
    pub item_id: String,
    pub source_sha256: String,
    pub codec_input_sha256: String,
    pub preprocessing_version: String,
    pub codec: CodecSpec,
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

/// Write the token container for a 48 kHz stereo float WAV. The audio is read
/// a second at a time.
fn write_container(
    input: &Path,
    output: &Path,
    spec: &CodecSpec,
    encode: &impl Fn(&Planar) -> Result<Vec<Frame>>,
) -> Result<Encoded> {
    let mut reader = hound::WavReader::new(BufReader::new(fs::File::open(input)?))?;
    let wav = reader.spec();
    if wav.sample_rate != CODEC_SAMPLE_RATE
        || wav.channels != CODEC_CHANNELS
        || wav.sample_format != hound::SampleFormat::Float
    {
        return Err(anyhow!("Codec input must be 48 kHz stereo float."));
    }
    let mut segments = Vec::new();
    let mut payload = Vec::new();
    let mut samples = 0u64;
    let mut frames = 0u64;
    let mut add = |segment: Segment| -> Result<()> {
        let codes = encode(&segment.samples)?;
        // FSCODEC1 stores each segment as a [codebook, frame] array.
        for book in 0..usize::from(CODEBOOK_COUNT) {
            payload.extend(
                codes
                    .iter()
                    .flat_map(|frame| frame.get(book).copied().unwrap_or_default().to_le_bytes()),
            );
        }
        frames += codes.len() as u64;
        segments.push(serde_json::json!({"frame_count": codes.len(), "scale": segment.scale}));
        Ok(())
    };
    let mut framer = Framer::new();
    let mut source = reader.samples::<f32>();
    loop {
        let mut channels = [Vec::new(), Vec::new()];
        while channels[0].len() < CODEC_SAMPLE_RATE as usize {
            let Some(left) = source.next() else { break };
            let right = source
                .next()
                .ok_or_else(|| anyhow!("Codec input ends inside a frame."))?;
            channels[0].push(left?);
            channels[1].push(right?);
        }
        if channels[0].is_empty() {
            break;
        }
        samples += channels[0].len() as u64;
        for segment in framer.push(&Planar::from_channels(channels.into())?)? {
            add(segment)?;
        }
    }
    for segment in framer.finish() {
        add(segment)?;
    }
    if segments.is_empty() {
        return Err(anyhow!("Codec input is empty."));
    }
    let segment_count = segments.len();
    let header = serde_json::to_vec(&serde_json::json!({
        "format_version": spec.format_version, "codec_id": spec.codec_id, "codec_package": spec.package,
        "sample_rate": spec.sample_rate, "channels": spec.channels, "bandwidth_kbps": spec.target_bandwidth_kbps,
        "codebook_size": spec.codebook_size, "codebook_count": spec.codebook_count, "frame_rate": spec.frame_rate,
        "segment_seconds": spec.segment_seconds, "overlap_fraction": spec.overlap_fraction,
        "normalization": spec.normalization, "original_sample_count": samples,
        "segments": segments, "token_frame_count": frames,
    }))?;
    let mut file = fs::File::create_new(output)?;
    file.write_all(b"FSCODEC1")?;
    file.write_all(&u32::try_from(header.len())?.to_le_bytes())?;
    file.write_all(&header)?;
    file.write_all(&payload)?;
    file.sync_all()?;
    Ok(Encoded {
        segment_count,
        token_frame_count: frames,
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
    codec_input_digest: &str,
    codec_input_path: &Path,
    encoder: &CudaEncodecEncoder,
) -> Result<TokenizedAudioReceipt> {
    let spec = CodecSpec::default();
    spec.validate()?;
    let staging = root.join("codec-staging");
    fs::create_dir_all(&staging)?;
    let nonce = WORKER_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = staging.join(format!("encodec-{}-{nonce}.fsc", std::process::id()));

    let encoded = write_container(codec_input_path, &temporary, &spec, &|audio| {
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
        "codec-tokens/{}/encodec-48khz-6kbps-v{}/{}/{}.fsc",
        dataset_id,
        CODEC_FORMAT_VERSION,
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
        codec_input_sha256: codec_input_digest.to_owned(),
        preprocessing_version: audio_preprocess::CODEC_INPUT_VERSION.to_owned(),
        codec: spec,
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
    card: u32,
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
    let (host, runtime) = (OnceCell::new(), OnceCell::new());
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
            if runtime.get().is_none() {
                let _ = runtime.set(
                    CudaRuntime::new(card).with_context(|| format!("Cannot use card {card}."))?,
                );
            }
            let (Some(runtime), Some(host)) = (runtime.get(), host.get()) else {
                return Err(anyhow!("No encoder."));
            };
            let matmul = Matmul::best(std::slice::from_ref(runtime))?;
            encoder = Some(CudaEncodecEncoder::with_matmul(runtime, host, matmul)?);
        }
        let encoder = encoder.as_ref().ok_or_else(|| anyhow!("No encoder."))?;
        let staging = root.join("codec-input-staging");
        fs::create_dir_all(&staging)?;
        let nonce = WORKER_COUNTER.fetch_add(1, Ordering::Relaxed);
        let codec_input_path =
            staging.join(format!("codec-input-{}-{nonce}.wav", std::process::id()));
        let decoded_path = staging.join(format!("decoded-{}-{nonce}.wav", std::process::id()));
        let result = (|| {
            let decoded = decode_to_float_wav(&source_path, &decoded_path).with_context(|| {
                format!("Codec input decoding failed for item '{}'.", item.item_id)
            })?;
            if !matches!(decoded.channels, 1 | 2) {
                return Err(anyhow!("EnCodec v1 accepts mono or stereo source audio; item '{}' has {} channels. Convert multichannel audio to stereo explicitly before tokenization.", item.item_id, decoded.channels));
            }
            audio_preprocess::codec_input_wav(&decoded_path, &codec_input_path)
                .with_context(|| format!("Resampling failed for item '{}'.", item.item_id))?;
            let codec_input_digest = audio_preprocess::sha256_file(&codec_input_path)?;
            tokenize_item(
                root,
                &manifest.dataset_id,
                &item.item_id,
                &item.audio_sha256,
                &codec_input_digest,
                &codec_input_path,
                encoder,
            )
            .with_context(|| format!("EnCodec tokenization failed for item '{}'.", item.item_id))
        })();
        let _ = fs::remove_file(&decoded_path);
        let _ = fs::remove_file(&codec_input_path);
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
    if receipt.preprocessing_version != audio_preprocess::CODEC_INPUT_VERSION {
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
        let encoded = write_container(&input, &output, &CodecSpec::default(), &|audio| {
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
        let segments = crate::codec_training_data::read_tokens(&output).unwrap();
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
        write(Some(audio_preprocess::CODEC_INPUT_VERSION));
        assert!(stored_tokens(&root, &receipt, "a").is_some());
        for stale in [None, Some("older")] {
            write(stale);
            assert!(stored_tokens(&root, &receipt, "a").is_none());
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn selected_encodec_spec_is_versioned_and_consistent() {
        let spec = CodecSpec::default();
        assert!(spec.validate().is_ok());
        assert_eq!(spec.codebook_count, 4);
        assert_eq!(spec.codebook_size, 1_024);
        assert_eq!(spec.frame_rate, 150);
    }

    #[test]
    fn codec_spec_rejects_unversioned_or_modified_layouts() {
        let spec = CodecSpec {
            codebook_count: 8,
            ..CodecSpec::default()
        };
        assert!(spec.validate().is_err());
    }
}
