//! Full-Song weights stored in the interoperable Hugging Face Safetensors format.
//! Architecture metadata is stored in Safetensors' string metadata map; tensor
//! payloads are validated against the Rust architecture contract before use.
use crate::generator_architecture::{GeneratorConfig, Precision};
use anyhow::{anyhow, Context, Result};
use safetensors::{Dtype, SafeTensors, serialize_to_file};
use safetensors::tensor::TensorView;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, path::Path, sync::atomic::{AtomicU64, Ordering}};

const FORMAT_VERSION: u32 = 1;
const MAX_PARAMETERS: u64 = 130_000_000;
const MAX_ARTIFACT_BYTES: u64 = 512 * 1024 * 1024;
const TENSOR_NAME: &str = "flat_parameters_v1";
const MANIFEST_KEY: &str = "fahrstuhl_manifest";
static COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralArtifactManifest {
    pub format: String,
    pub format_version: u32,
    pub model_id: String,
    pub architecture_id: String,
    pub config: GeneratorConfig,
    pub codec_id: String,
    pub codec_format_version: u32,
    pub tensor_name: String,
    pub tensor_dtype: String,
    pub tensor_shape: Vec<u64>,
    pub parameter_count: u64,
    pub payload_bytes: u64,
    pub payload_sha256: String,
    pub initialization: InitializationInfo,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InitializationInfo {
    pub scheme: String,
    pub seed: u64,
}
#[derive(Debug, Serialize)]
pub struct ArtifactReceipt {
    pub manifest: NeuralArtifactManifest,
    pub artifact_path: String,
    pub artifact_bytes: u64,
    pub artifact_sha256: String,
}

/// The one rule for model and job IDs, which become file names.
pub(crate) fn safe_id(value: &str) -> bool {
    !value.is_empty() && value.len() <= 96
        && value.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}
fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}
fn digest_file(path: &Path) -> Result<String> { Ok(digest(&fs::read(path)?)) }
fn next_random(state: &mut u64) -> u64 {
    *state ^= *state >> 12; *state ^= *state << 25; *state ^= *state >> 27;
    state.wrapping_mul(0x2545_f491_4f6c_dd1d)
}
fn initialized_payload(config: &GeneratorConfig, parameters: u64, seed: u64) -> Result<Vec<u8>> {
    let capacity = usize::try_from(parameters.checked_mul(4).ok_or_else(|| anyhow!("Tensor size overflow."))?)
        .context("Tensor does not fit address space.")?;
    let scale = (2.0f32 / config.hidden_size.max(1) as f32).sqrt();
    let d = u64::from(config.hidden_size);
    let f = u64::from(config.feed_forward_size);
    let block_size = 4 * d * d + 3 * d * f + 2 * d;
    let matrix_parameters = 4 * d * d + 3 * d * f;
    let embeddings = 2 * u64::from(config.codebook_count) * u64::from(config.codebook_size) * d;
    let memory_start = embeddings + u64::from(config.layers) * block_size;
    let memory_block_start = memory_start + u64::from(config.memory_tokens) * d;
    let mut state = seed.max(1);
    let mut buffer = Vec::with_capacity(capacity);
    for index in 0..parameters {
        let layers_end = embeddings + u64::from(config.layers) * block_size;
        let is_norm = if (embeddings..layers_end).contains(&index) {
            (index - embeddings) % block_size >= matrix_parameters
        } else if index >= memory_block_start {
            (index - memory_block_start) >= matrix_parameters
        } else { false };
        let value = if is_norm { 1.0 } else {
            let bits = (next_random(&mut state) >> 40) as u32;
            (bits as f32 / 16_777_215.0 * 2.0 - 1.0) * scale
        };
        buffer.extend_from_slice(&value.to_le_bytes());
    }
    Ok(buffer)
}

pub fn initialize(root: &Path, model_id: &str, config: GeneratorConfig, seed: u64) -> Result<ArtifactReceipt> {
    if !safe_id(model_id) { return Err(anyhow!("Model ID must contain only ASCII letters, digits, '-' or '_' and be at most 96 characters.")); }
    config.validate()?;
    if config.precision != Precision::Float32 { return Err(anyhow!("Safetensors Full-Song initialization currently stores float32 weights only.")); }
    let parameter_count = config.parameter_count()?;
    if parameter_count == 0 || parameter_count > MAX_PARAMETERS { return Err(anyhow!("Parameter count exceeds the bounded Safetensors artifact limit.")); }
    let payload = initialized_payload(&config, parameter_count, seed)?;
    let payload_sha256 = digest(&payload);
    let directory = root.join("models").join("full-song").join(model_id);
    fs::create_dir_all(&directory)?;
    let nonce = COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = directory.join(format!(".artifact-{}-{nonce}.safetensors.tmp", std::process::id()));
    let destination = directory.join("weights.safetensors");
    let manifest = NeuralArtifactManifest {
        format: "safetensors".to_owned(), format_version: FORMAT_VERSION,
        model_id: model_id.to_owned(), architecture_id: config.architecture_id.clone(),
        codec_id: config.codec_id.clone(), codec_format_version: config.codec_format_version,
        tensor_name: TENSOR_NAME.to_owned(), tensor_dtype: "F32".to_owned(),
        tensor_shape: vec![parameter_count], parameter_count, payload_bytes: (payload.len()) as u64,
        payload_sha256, initialization: InitializationInfo {
            scheme: "seeded-xorshift64star-uniform-v1".to_owned(), seed
        }, config,
    };
    let metadata_json = serde_json::to_string(&manifest)?;
    let mut metadata = HashMap::new();
    metadata.insert(MANIFEST_KEY.to_owned(), metadata_json);
    let shape = vec![usize::try_from(parameter_count)?];
    let tensor = TensorView::new(Dtype::F32, shape, &payload)?;
    let result = (|| -> Result<ArtifactReceipt> {
        serialize_to_file(vec![(TENSOR_NAME, tensor)], Some(metadata), &temporary)
            .context("Could not serialize Safetensors model weights")?;
        let size = fs::metadata(&temporary)?.len();
        if size > MAX_ARTIFACT_BYTES { return Err(anyhow!("Safetensors artifact exceeds the configured size limit.")); }
        fs::rename(&temporary, &destination)?;
        let artifact_bytes = fs::metadata(&destination)?.len();
        let artifact_sha256 = digest_file(&destination)?;
        Ok(ArtifactReceipt { manifest, artifact_path: destination.to_string_lossy().into_owned(), artifact_bytes, artifact_sha256 })
    })();
    if result.is_err() { let _ = fs::remove_file(&temporary); }
    result
}

/// Validate a Full-Song Safetensors artifact and return its F32 flat parameter
/// vector in the exact order described by the embedded v1 manifest.
pub fn load_f32_parameters(
    path: &Path,
    expected_model_id: Option<&str>,
) -> Result<(NeuralArtifactManifest, Vec<f32>)> {
    let manifest = validate(path, expected_model_id)?;
    let bytes = fs::read(path).with_context(|| format!("Cannot read artifact {}", path.display()))?;
    let tensors = SafeTensors::deserialize(&bytes).context("Invalid Safetensors tensor payload")?;
    let tensor = tensors.tensor(TENSOR_NAME)?;
    let (chunks, remainder) = tensor.data().as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(anyhow!("Safetensors F32 parameter payload has a partial trailing value."));
    }
    let values = chunks.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect::<Vec<_>>();
    if values.len() as u64 != manifest.parameter_count {
        return Err(anyhow!("Safetensors F32 parameter count changed after validation."));
    }
    Ok((manifest, values))
}

pub fn validate(path: &Path, expected_model_id: Option<&str>) -> Result<NeuralArtifactManifest> {
    let size = fs::metadata(path).with_context(|| format!("Cannot stat artifact {}", path.display()))?.len();
    if size == 0 || size > MAX_ARTIFACT_BYTES { return Err(anyhow!("Safetensors artifact size is outside the permitted range.")); }
    let bytes = fs::read(path).with_context(|| format!("Cannot read artifact {}", path.display()))?;
    let (_, header) = SafeTensors::read_metadata(&bytes).context("Invalid Safetensors header")?;
    let metadata = header.metadata().as_ref()
        .and_then(|values| values.get(MANIFEST_KEY))
        .ok_or_else(|| anyhow!("Safetensors metadata does not contain the Full-Song manifest."))?;
    let manifest: NeuralArtifactManifest = serde_json::from_str(metadata)?;
    // The ID comes from an untrusted file and callers build file names from it.
    if !safe_id(&manifest.model_id) { return Err(anyhow!("Safetensors manifest has an unusable model ID.")); }
    let tensors = SafeTensors::deserialize(&bytes).context("Invalid Safetensors tensor payload")?;
    if manifest.format != "safetensors" || manifest.format_version != FORMAT_VERSION
        || manifest.architecture_id != crate::generator_architecture::ARCHITECTURE_ID
        || manifest.codec_id != crate::codec_runtime::CODEC_ID || manifest.codec_format_version != 1
        || manifest.tensor_dtype != "F32" || manifest.tensor_name != TENSOR_NAME
        || manifest.parameter_count == 0 || manifest.parameter_count > MAX_PARAMETERS
        || manifest.tensor_shape != vec![manifest.parameter_count]
        || manifest.payload_bytes != manifest.parameter_count * 4
        || manifest.config.parameter_count()? != manifest.parameter_count
        || manifest.config.precision != Precision::Float32
        || expected_model_id.is_some_and(|id| id != manifest.model_id) {
        return Err(anyhow!("Safetensors manifest is incompatible with the supported Full-Song architecture."));
    }
    if tensors.len() != 1 || !tensors.names().contains(&TENSOR_NAME) {
        return Err(anyhow!("Safetensors must contain exactly the expected Full-Song parameter tensor."));
    }
    let tensor = tensors.tensor(TENSOR_NAME)?;
    if tensor.dtype() != Dtype::F32 || tensor.shape() != [usize::try_from(manifest.parameter_count)?] {
        return Err(anyhow!("Safetensors tensor dtype or shape does not match the manifest."));
    }
    if digest(tensor.data()) != manifest.payload_sha256 {
        return Err(anyhow!("Safetensors parameter tensor SHA-256 mismatch."));
    }
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator_architecture::ARCHITECTURE_ID;
    fn small_config() -> GeneratorConfig {
        GeneratorConfig { layers: 2, hidden_size: 128, attention_heads: 8,
            feed_forward_size: 256, context_frames: 300, chunk_frames: 300,
            memory_tokens: 8, ..GeneratorConfig::default() }
    }
    #[test]
    fn seeded_initialization_is_reproducible_and_validates() {
        let root = std::env::temp_dir().join(format!("full-song-artifact-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let first = initialize(&root, "seeded-test", small_config(), 42).unwrap();
        let checked = validate(Path::new(&first.artifact_path), Some("seeded-test")).unwrap();
        let (loaded_manifest, loaded_parameters) = load_f32_parameters(
            Path::new(&first.artifact_path), Some("seeded-test"),
        ).unwrap();
        assert_eq!(loaded_manifest.parameter_count as usize, loaded_parameters.len());
        assert_eq!(loaded_manifest.payload_sha256, checked.payload_sha256);
        assert_eq!(checked.architecture_id, ARCHITECTURE_ID);
        assert_eq!(checked.parameter_count, first.manifest.parameter_count);
        let second = initialize(&root, "seeded-test", small_config(), 42).unwrap();
        assert_eq!(first.artifact_sha256, second.artifact_sha256);
        let _ = fs::remove_dir_all(root);
    }
    #[test]
    fn rejects_a_model_id_that_would_leave_its_folder() {
        let root = std::env::temp_dir().join(format!("full-song-artifact-path-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let receipt = initialize(&root, "path-test", small_config(), 7).unwrap();
        let original = fs::read(&receipt.artifact_path).unwrap();
        // The header keeps its length, so only the ID changes.
        let at = original.windows(9).position(|window| window == b"path-test").unwrap();
        let mut crafted = original.clone();
        crafted[at..at + 9].copy_from_slice(b"../x-test");
        fs::write(&receipt.artifact_path, crafted).unwrap();
        let error = validate(Path::new(&receipt.artifact_path), None).unwrap_err();
        assert!(error.to_string().contains("unusable model ID"), "{error}");
        let _ = fs::remove_dir_all(root);
    }
    #[test]
    fn rejects_wrong_identity_and_corrupt_payload() {
        let root = std::env::temp_dir().join(format!("full-song-artifact-corrupt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let receipt = initialize(&root, "corrupt-test", small_config(), 7).unwrap();
        assert!(validate(Path::new(&receipt.artifact_path), Some("other-id")).is_err());
        let mut bytes = fs::read(&receipt.artifact_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        fs::write(&receipt.artifact_path, bytes).unwrap();
        assert!(validate(Path::new(&receipt.artifact_path), Some("corrupt-test")).is_err());
        let _ = fs::remove_dir_all(root);
    }
}
