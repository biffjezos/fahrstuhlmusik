//! Every model, of any type, is one Safetensors file in its own folder. Saving,
//! loading, copying, deleting and listing are the same for all of them; only
//! `inspect` looks at what type a file holds.
use crate::{neural_artifact, spectral};
use anyhow::{anyhow, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const FILE: &str = "model.safetensors";
/// Set beside a model that has been trained here or was brought in from outside.
const TRAINED: &str = "trained";
const MAX_HEADER_BYTES: u64 = 1 << 20;
const METADATA: &str = "__metadata__";
static COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ModelType {
    Spectral,
    Transformer,
}

/// What a model file says about itself.
#[derive(Debug, Serialize)]
pub(crate) struct Info {
    pub(crate) model_id: String,
    #[serde(rename = "type")]
    pub(crate) model_type: ModelType,
    pub(crate) parameter_count: u64,
    /// `None` if the file cannot tell; the folder's mark then decides.
    pub(crate) trained: Option<bool>,
    pub(crate) training: Value,
}

pub(crate) fn folder(root: &Path, id: &str) -> PathBuf {
    root.join("models").join(id)
}

pub(crate) fn file(root: &Path, id: &str) -> PathBuf {
    folder(root, id).join(FILE)
}

fn checked(id: &str) -> Result<&str> {
    if neural_artifact::safe_id(id) {
        Ok(id)
    } else {
        Err(anyhow!(
            "A model name may hold ASCII letters, digits, '-' and '_', at most 96 characters."
        ))
    }
}

/// The JSON header of a Safetensors file and how many bytes it takes with its
/// length field.
fn header(mut source: impl Read) -> Result<(Value, u64)> {
    let mut length = [0; 8];
    source
        .read_exact(&mut length)
        .context("Not a model file.")?;
    let length = u64::from_le_bytes(length);
    if length > MAX_HEADER_BYTES {
        return Err(anyhow!("Not a model file."));
    }
    let mut bytes = Vec::new();
    source.take(length).read_to_end(&mut bytes)?;
    let header = serde_json::from_slice(&bytes).context("Not a model file.")?;
    Ok((header, length + 8))
}

/// Check a model file of any type completely and describe it.
pub(crate) fn inspect(path: &Path) -> Result<Info> {
    let (header, _) = header(fs::File::open(path).context("No such model.")?)?;
    let holds = |key| header.get(METADATA).and_then(|m| m.get(key)).is_some();
    let info = if holds(neural_artifact::MANIFEST_KEY) {
        let manifest = neural_artifact::validate(path, None)?;
        let config = manifest.config;
        Info {
            model_id: manifest.model_id,
            model_type: ModelType::Transformer,
            parameter_count: manifest.parameter_count,
            trained: None,
            training: json!({
                "sample_rate": config.sample_rate, "layers": config.layers,
                "hidden_size": config.hidden_size,
            }),
        }
    } else if holds(spectral::MANIFEST_KEY) {
        let (model_id, model) = spectral::Model::load(&fs::read(path)?)?;
        Info {
            model_id,
            model_type: ModelType::Spectral,
            parameter_count: model.parameter_count(),
            trained: Some(model.frames_learned > 0),
            training: json!({"sample_rate": spectral::SAMPLE_RATE, "frames": model.frames_learned}),
        }
    } else {
        return Err(anyhow!("Not a model file of a known type."));
    };
    checked(&info.model_id)?;
    Ok(info)
}

/// Every stored model that passes its check, by name.
pub(crate) fn list(root: &Path) -> Result<Vec<Value>> {
    let entries = match fs::read_dir(root.join("models")) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let mut models = Vec::new();
    for entry in entries {
        let id = entry?.file_name().to_string_lossy().into_owned();
        if !neural_artifact::safe_id(&id) {
            continue;
        }
        let Ok(mut info) = inspect(&file(root, &id)) else {
            continue;
        };
        info.model_id = id.clone();
        info.trained = info
            .trained
            .or_else(|| Some(folder(root, &id).join(TRAINED).is_file()));
        models.push(serde_json::to_value(info)?);
    }
    models.sort_by(|a, b| a["model_id"].as_str().cmp(&b["model_id"].as_str()));
    Ok(models)
}

pub(crate) fn mark_trained(root: &Path, id: &str) -> Result<()> {
    Ok(fs::write(folder(root, id).join(TRAINED), b"")?)
}

/// Replace a model's file as a whole.
pub(crate) fn write(root: &Path, id: &str, bytes: &[u8]) -> Result<()> {
    let folder = folder(root, checked(id)?);
    fs::create_dir_all(&folder)?;
    let pending = folder.join(format!(
        ".pending-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&pending, bytes)?;
    fs::rename(&pending, folder.join(FILE))?;
    Ok(())
}

/// Store a model file under the name it carries. `Ok(None)`: that name is
/// taken, and nothing is overwritten.
pub(crate) fn add(root: &Path, bytes: &[u8]) -> Result<Option<String>> {
    fs::create_dir_all(root.join("models"))?;
    let pending = root.join("models").join(format!(
        ".import-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&pending, bytes)?;
    let stored = (|| -> Result<Option<String>> {
        let id = inspect(&pending)?.model_id;
        match fs::create_dir(folder(root, &id)) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => return Ok(None),
            Err(error) => return Err(error.into()),
        }
        fs::rename(&pending, file(root, &id))?;
        Ok(Some(id))
    })();
    let _ = fs::remove_file(&pending);
    stored
}

/// The same model file under another name.
fn renamed(bytes: &[u8], id: &str) -> Result<Vec<u8>> {
    let (mut header, data_at) = header(bytes)?;
    let metadata = header
        .get_mut(METADATA)
        .and_then(Value::as_object_mut)
        .ok_or_else(|| anyhow!("Not a model file."))?;
    for value in metadata.values_mut() {
        let parsed = value
            .as_str()
            .and_then(|text| serde_json::from_str::<Value>(text).ok());
        if let Some(Value::Object(mut manifest)) = parsed {
            manifest.insert("model_id".into(), json!(id));
            *value = json!(serde_json::to_string(&manifest)?);
        }
    }
    let mut text = serde_json::to_vec(&header)?;
    text.resize(text.len().next_multiple_of(8), b' ');
    let data = bytes
        .get(usize::try_from(data_at)?..)
        .ok_or_else(|| anyhow!("Not a model file."))?;
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&text);
    out.extend_from_slice(data);
    Ok(out)
}

/// `Ok(false)`: the new name is taken.
pub(crate) fn copy(root: &Path, from: &str, to: &str) -> Result<bool> {
    let bytes = fs::read(file(root, checked(from)?)).context("No such model.")?;
    if add(root, &renamed(&bytes, checked(to)?)?)?.is_none() {
        return Ok(false);
    }
    if folder(root, from).join(TRAINED).is_file() {
        mark_trained(root, to)?;
    }
    Ok(true)
}

pub(crate) fn delete(root: &Path, id: &str) -> Result<()> {
    fs::remove_dir_all(folder(root, checked(id)?)).context("No such model.")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator_architecture::GeneratorConfig;

    fn root(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("model-store-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        root
    }

    #[test]
    fn every_type_is_saved_copied_loaded_and_deleted_the_same_way() {
        let root = root("all");
        let config = GeneratorConfig {
            layers: 2,
            hidden_size: 128,
            attention_heads: 8,
            feed_forward_size: 256,
            context_frames: 300,
            chunk_frames: 300,
            memory_tokens: 8,
            ..GeneratorConfig::default()
        };
        neural_artifact::initialize(&root, "transformer-a", config, 7).unwrap();
        let spectral = spectral::Model::default().save("spectral-a").unwrap();
        assert_eq!(add(&root, &spectral).unwrap().unwrap(), "spectral-a");
        assert_eq!(add(&root, &spectral).unwrap(), None);

        for (id, to) in [
            ("transformer-a", "transformer-b"),
            ("spectral-a", "spectral-b"),
        ] {
            assert!(copy(&root, id, to).unwrap());
            assert!(!copy(&root, id, to).unwrap());
            assert_eq!(inspect(&file(&root, to)).unwrap().model_id, to);
        }
        assert_eq!(list(&root).unwrap().len(), 4);
        // The training library loads the renamed copy too.
        let copy_of = fs::read(file(&root, "transformer-b")).unwrap();
        let loaded = hmmly_ml_audio::artifact::load(copy_of.as_slice()).unwrap();
        assert_eq!(loaded.model_id(), "transformer-b");

        let exported = fs::read(file(&root, "transformer-b")).unwrap();
        delete(&root, "transformer-b").unwrap();
        assert_eq!(add(&root, &exported).unwrap().unwrap(), "transformer-b");
        assert!(delete(&root, "nothing").is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn other_files_and_names_are_refused() {
        let root = root("refused");
        assert!(add(&root, b"not a model").is_err());
        let outside = spectral::Model::default().save("../outside").unwrap();
        assert!(add(&root, &outside).is_err());
        assert!(list(&root).unwrap().is_empty());
        fs::remove_dir_all(root).unwrap();
    }
}
