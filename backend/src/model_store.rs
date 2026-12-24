//! Every model, of any type, is one Safetensors file in its own folder. Saving,
//! loading, copying, deleting and listing are the same for all of them; only
//! `inspect` looks at what type a file holds.
use crate::{neural_artifact, spectral};
use anyhow::{anyhow, Context, Result};
use safetensors::SafeTensors;
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const FILE: &str = "model.safetensors";
/// Set beside a model that has been trained here or was brought in from outside.
const TRAINED: &str = "trained";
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

/// A model's folder. Every path into the store is made here, so a name that
/// could lead out of it goes no further.
pub(crate) fn folder(root: &Path, id: &str) -> Result<PathBuf> {
    if !neural_artifact::safe_id(id) {
        return Err(anyhow!(
            "A model name may hold ASCII letters, digits, '-' and '_', at most 96 characters."
        ));
    }
    Ok(root.join("models").join(id))
}

pub(crate) fn file(root: &Path, id: &str) -> Result<PathBuf> {
    Ok(folder(root, id)?.join(FILE))
}

/// Check a model file of any type completely and describe it.
pub(crate) fn inspect(path: &Path) -> Result<Info> {
    let bytes = fs::read(path).context("No such model.")?;
    let (_, header) = SafeTensors::read_metadata(&bytes).context("Not a model file.")?;
    let holds = |key: &str| {
        header
            .metadata()
            .as_ref()
            .is_some_and(|m| m.contains_key(key))
    };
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
        let (model_id, model) = spectral::Model::load(&bytes)?;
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
    // The name inside an uploaded file becomes a folder name.
    folder(Path::new(""), &info.model_id)?;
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
        let Ok(mut info) = file(root, &id).and_then(|path| inspect(&path)) else {
            continue;
        };
        info.model_id = id.clone();
        let marked = folder(root, &id)?.join(TRAINED).is_file();
        info.trained = info.trained.or(Some(marked));
        models.push(serde_json::to_value(info)?);
    }
    models.sort_by(|a, b| a["model_id"].as_str().cmp(&b["model_id"].as_str()));
    Ok(models)
}

pub(crate) fn mark_trained(root: &Path, id: &str) -> Result<()> {
    Ok(fs::write(folder(root, id)?.join(TRAINED), b"")?)
}

/// Replace a model's file as a whole.
pub(crate) fn write(root: &Path, id: &str, bytes: &[u8]) -> Result<()> {
    let folder = folder(root, id)?;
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
        match fs::create_dir(folder(root, &id)?) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => return Ok(None),
            Err(error) => return Err(error.into()),
        }
        fs::rename(&pending, file(root, &id)?)?;
        Ok(Some(id))
    })();
    let _ = fs::remove_file(&pending);
    stored
}

/// The same model file under another name: each manifest in its metadata
/// carries the new one.
fn renamed(bytes: &[u8], id: &str) -> Result<Vec<u8>> {
    let (_, header) = SafeTensors::read_metadata(bytes).context("Not a model file.")?;
    let mut metadata = header
        .metadata()
        .clone()
        .ok_or_else(|| anyhow!("Not a model file."))?;
    for value in metadata.values_mut() {
        if let Ok(Value::Object(mut manifest)) = serde_json::from_str(value) {
            manifest.insert("model_id".into(), json!(id));
            *value = serde_json::to_string(&manifest)?;
        }
    }
    let tensors = SafeTensors::deserialize(bytes).context("Not a model file.")?;
    Ok(safetensors::serialize(tensors.tensors(), Some(metadata))?)
}

/// `Ok(false)`: the new name is taken.
pub(crate) fn copy(root: &Path, from: &str, to: &str) -> Result<bool> {
    let bytes = fs::read(file(root, from)?).context("No such model.")?;
    // A new name that is not allowed is refused with the file it would be in.
    folder(root, to)?;
    if add(root, &renamed(&bytes, to)?)?.is_none() {
        return Ok(false);
    }
    if folder(root, from)?.join(TRAINED).is_file() {
        mark_trained(root, to)?;
    }
    Ok(true)
}

pub(crate) fn delete(root: &Path, id: &str) -> Result<()> {
    fs::remove_dir_all(folder(root, id)?).context("No such model.")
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

    fn small_config() -> GeneratorConfig {
        GeneratorConfig {
            layers: 2,
            hidden_size: 128,
            attention_heads: 8,
            feed_forward_size: 256,
            context_frames: 300,
            chunk_frames: 300,
            memory_tokens: 8,
            ..GeneratorConfig::example()
        }
    }

    #[test]
    fn every_type_is_saved_copied_loaded_and_deleted_the_same_way() {
        let root = root("all");
        neural_artifact::initialize(&root, "transformer-a", small_config(), 7).unwrap();
        let spectral = spectral::Model::default().save("spectral-a").unwrap();
        assert_eq!(add(&root, &spectral).unwrap().unwrap(), "spectral-a");
        assert_eq!(add(&root, &spectral).unwrap(), None);

        for (id, to) in [
            ("transformer-a", "transformer-b"),
            ("spectral-a", "spectral-b"),
        ] {
            assert!(copy(&root, id, to).unwrap());
            assert!(!copy(&root, id, to).unwrap());
            assert_eq!(inspect(&file(&root, to).unwrap()).unwrap().model_id, to);
        }
        assert_eq!(list(&root).unwrap().len(), 4);
        // The training library loads the renamed copy too.
        let copy_of = fs::read(file(&root, "transformer-b").unwrap()).unwrap();
        let loaded = hmmly_ml_audio::artifact::load(copy_of.as_slice()).unwrap();
        assert_eq!(loaded.model_id(), "transformer-b");

        let exported = fs::read(file(&root, "transformer-b").unwrap()).unwrap();
        delete(&root, "transformer-b").unwrap();
        assert_eq!(add(&root, &exported).unwrap().unwrap(), "transformer-b");
        assert!(delete(&root, "nothing").is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_name_cannot_lead_out_of_the_store() {
        let root = root("outside");
        // A model file beside the store, as `%2F` in a route would reach it.
        fs::create_dir_all(root.join("models")).unwrap();
        fs::create_dir_all(root.join("secret")).unwrap();
        fs::write(root.join("secret").join(FILE), b"x").unwrap();
        for name in ["../secret", "..", "a/b", ""] {
            assert!(file(&root, name).is_err(), "{name}");
            assert!(delete(&root, name).is_err());
            assert!(copy(&root, name, "copy").is_err());
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_new_model_never_replaces_a_stored_one() {
        let root = root("taken");
        let spectral = spectral::Model::default().save("taken").unwrap();
        add(&root, &spectral).unwrap().unwrap();
        assert!(neural_artifact::initialize(&root, "taken", small_config(), 7).is_err());
        assert_eq!(fs::read(file(&root, "taken").unwrap()).unwrap(), spectral);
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
