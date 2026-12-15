//! Safe, versioned Full-Song neural weight artifacts.
//!
//! The FSTENSOR1 container is a JSON manifest followed by a little-endian
//! float32 parameter tensor. It never deserializes executable/pickle content.
use crate::generator_architecture::{GeneratorConfig, Precision};
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs::{self, File}, io::{Read, Write, BufReader, BufWriter}, path::Path, sync::atomic::{AtomicU64, Ordering}};

const MAGIC: &[u8; 8] = b"FSTENSR1";
const FORMAT_VERSION: u32 = 1;
const MAX_HEADER: usize = 1024 * 1024;
const MAX_PARAMETERS: u64 = 1_000_000_000;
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

fn safe_id(value: &str) -> bool {
    !value.is_empty() && value.len() <= 96
        && value.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}
fn digest_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop { let n = file.read(&mut buffer)?; if n == 0 { break; } hash.update(&buffer[..n]); }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}
fn next_random(state: &mut u64) -> u64 {
    *state ^= *state >> 12; *state ^= *state << 25; *state ^= *state >> 27;
    state.wrapping_mul(0x2545_f491_4f6c_dd1d)
}
fn write_payload(path: &Path, config: &GeneratorConfig, parameters: u64, seed: u64) -> Result<()> {
    let file = File::options().write(true).create_new(true).open(path)?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
    let scale = (2.0f32 / config.hidden_size.max(1) as f32).sqrt();
    let d = u64::from(config.hidden_size);
    let f = u64::from(config.feed_forward_size);
    let block_size = 4 * d * d + 3 * d * f + 2 * d;
    let matrix_parameters = 4 * d * d + 3 * d * f;
    let embeddings = 2 * u64::from(config.codebook_count) * u64::from(config.codebook_size) * d;
    let memory_start = embeddings + u64::from(config.layers) * block_size;
    let memory_block_start = memory_start + u64::from(config.memory_tokens) * d;
    let mut state = seed.max(1);
    let mut buffer = Vec::with_capacity(256 * 1024);
    for index in 0..parameters {
        let in_block_norm = |start: u64, block_index: u64| {
            let local = index.saturating_sub(start + block_index * block_size);
            index >= start + block_index * block_size + matrix_parameters
                && local < matrix_parameters + 2 * d
        };
        let is_norm = (0..u64::from(config.layers)).any(|layer| in_block_norm(embeddings, layer))
            || in_block_norm(memory_block_start, 0);
        let value = if is_norm { 1.0 } else {
            let bits = (next_random(&mut state) >> 40) as u32;
            let unit = bits as f32 / 16_777_215.0;
            (unit * 2.0 - 1.0) * scale
        };
        buffer.extend_from_slice(&value.to_le_bytes());
        if buffer.len() >= 256 * 1024 { writer.write_all(&buffer)?; buffer.clear(); }
    }
    if !buffer.is_empty() { writer.write_all(&buffer)?; }
    writer.flush()?; writer.get_ref().sync_all()?;
    Ok(())
}

pub fn initialize(root: &Path, model_id: &str, config: GeneratorConfig, seed: u64) -> Result<ArtifactReceipt> {
    if !safe_id(model_id) { return Err(anyhow!("Model ID must contain only ASCII letters, digits, '-' or '_' and be at most 96 characters.")); }
    config.validate()?;
    if config.precision != Precision::Float32 { return Err(anyhow!("FSTENSOR1 currently stores float32 weights only; select float32 precision.")); }
    let parameter_count = config.parameter_count()?;
    if parameter_count == 0 || parameter_count > MAX_PARAMETERS { return Err(anyhow!("Parameter count exceeds the safe artifact limit.")); }
    let directory = root.join("models").join("full-song").join(model_id);
    fs::create_dir_all(&directory)?;
    let nonce = COUNTER.fetch_add(1, Ordering::Relaxed);
    let payload_temp = directory.join(format!(".payload-{}-{nonce}.tmp", std::process::id()));
    let artifact_temp = directory.join(format!(".artifact-{}-{nonce}.tmp", std::process::id()));
    let result = (|| {
        write_payload(&payload_temp, &config, parameter_count, seed)?;
        let payload_sha256 = digest_file(&payload_temp)?;
        let payload_bytes = parameter_count.checked_mul(4).ok_or_else(|| anyhow!("Payload size overflow."))?;
        let manifest = NeuralArtifactManifest {
            format: "fahrstuhl-fstensor".to_owned(), format_version: FORMAT_VERSION,
            model_id: model_id.to_owned(), architecture_id: config.architecture_id.clone(),
            codec_id: config.codec_id.clone(), codec_format_version: config.codec_format_version,
            tensor_name: "flat_parameters_v1".to_owned(), tensor_dtype: "float32_le".to_owned(),
            tensor_shape: vec![parameter_count], parameter_count, payload_bytes, payload_sha256,
            initialization: InitializationInfo { scheme: "seeded-xorshift64star-uniform-v1".to_owned(), seed },
            config,
        };
        let header = serde_json::to_vec(&manifest)?;
        if header.is_empty() || header.len() > MAX_HEADER { return Err(anyhow!("Artifact manifest exceeds header size limit.")); }
        let output = File::options().write(true).create_new(true).open(&artifact_temp)?;
        let mut writer = BufWriter::new(output);
        writer.write_all(MAGIC)?;
        writer.write_all(&(header.len() as u32).to_le_bytes())?;
        writer.write_all(&header)?;
        let mut input = BufReader::new(File::open(&payload_temp)?);
        std::io::copy(&mut input, &mut writer)?;
        writer.flush()?; writer.get_ref().sync_all()?; drop(writer);
        let destination = directory.join("weights.fst");
        fs::rename(&artifact_temp, &destination)?;
        let _ = fs::remove_file(&payload_temp);
        let artifact_bytes = fs::metadata(&destination)?.len();
        let artifact_sha256 = digest_file(&destination)?;
        Ok(ArtifactReceipt { manifest, artifact_path: destination.to_string_lossy().into_owned(), artifact_bytes, artifact_sha256 })
    })();
    if result.is_err() { let _ = fs::remove_file(&payload_temp); let _ = fs::remove_file(&artifact_temp); }
    result
}

pub fn validate(path: &Path, expected_model_id: Option<&str>) -> Result<NeuralArtifactManifest> {
    let mut reader = BufReader::new(File::open(path).with_context(|| format!("Cannot open artifact {}", path.display()))?);
    let mut magic = [0u8; 8]; reader.read_exact(&mut magic)?;
    if &magic != MAGIC { return Err(anyhow!("Invalid FSTENSOR1 magic.")); }
    let mut length = [0u8; 4]; reader.read_exact(&mut length)?;
    let header_len = u32::from_le_bytes(length) as usize;
    if header_len == 0 || header_len > MAX_HEADER { return Err(anyhow!("Invalid artifact header length.")); }
    let mut header = vec![0u8; header_len]; reader.read_exact(&mut header)?;
    let manifest: NeuralArtifactManifest = serde_json::from_slice(&header)?;
    if manifest.format != "fahrstuhl-fstensor" || manifest.format_version != FORMAT_VERSION
        || manifest.architecture_id != crate::generator_architecture::ARCHITECTURE_ID
        || manifest.codec_id != crate::codec_runtime::CODEC_ID || manifest.codec_format_version != 1
        || manifest.tensor_dtype != "float32_le" || manifest.tensor_name != "flat_parameters_v1"
        || manifest.parameter_count == 0 || manifest.parameter_count > MAX_PARAMETERS
        || manifest.tensor_shape != vec![manifest.parameter_count]
        || manifest.payload_bytes != manifest.parameter_count * 4
        || manifest.config.parameter_count()? != manifest.parameter_count
        || manifest.config.precision != Precision::Float32
        || expected_model_id.is_some_and(|id| id != manifest.model_id) {
        return Err(anyhow!("Artifact manifest is incompatible with the supported Full-Song architecture."));
    }
    let mut hash = Sha256::new();
    let mut remaining = manifest.payload_bytes;
    let mut buffer = [0u8; 1024 * 1024];
    while remaining > 0 {
        let wanted = remaining.min(buffer.len() as u64) as usize;
        reader.read_exact(&mut buffer[..wanted])?;
        hash.update(&buffer[..wanted]);
        remaining -= wanted as u64;
    }
    let actual: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if actual != manifest.payload_sha256 { return Err(anyhow!("Artifact tensor payload SHA-256 mismatch.")); }
    let mut trailing = [0u8; 1];
    if reader.read(&mut trailing)? != 0 { return Err(anyhow!("Unexpected trailing bytes after tensor payload.")); }
    Ok(manifest)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator_architecture::ARCHITECTURE_ID;

    fn small_config() -> GeneratorConfig {
        GeneratorConfig {
            layers: 2, hidden_size: 128, attention_heads: 8,
            feed_forward_size: 256, context_frames: 300, chunk_frames: 300,
            memory_tokens: 8, ..GeneratorConfig::default()
        }
    }

    #[test]
    fn seeded_initialization_is_reproducible_and_validates() {
        let root = std::env::temp_dir().join(format!("full-song-artifact-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let first = initialize(&root, "seeded-test", small_config(), 42).unwrap();
        let checked = validate(Path::new(&first.artifact_path), Some("seeded-test")).unwrap();
        assert_eq!(checked.architecture_id, ARCHITECTURE_ID);
        assert_eq!(checked.parameter_count, first.manifest.parameter_count);
        let second = initialize(&root, "seeded-test", small_config(), 42).unwrap();
        assert_eq!(first.artifact_sha256, second.artifact_sha256);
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
