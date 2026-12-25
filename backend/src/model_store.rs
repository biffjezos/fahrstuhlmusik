//! Every model, of any type, is one artifact in hmmly-ml's store under its
//! name, one version for each time it was written. A training job's checkpoint
//! and optimizer state are artifacts too. Only `inspect` looks at what type a
//! model file holds.
use crate::cards::{Claim, Lease};
use crate::{http::SUBJECT, neural_artifact, spectral};
use anyhow::{anyhow, Context, Result};
use hmmly_ml_server::scope;
use hmmly_ml_session::{ArtifactId, ArtifactStore, ArtifactWriter, SessionError};
use safetensors::SafeTensors;
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    io::{BufWriter, Read, Write},
};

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
    pub(crate) trained: bool,
    pub(crate) training: Value,
}

/// An artifact id of the server's one user. A job's files have a dot in their
/// name, which no model name can hold.
fn scoped(prefix: &str, name: &str) -> Result<ArtifactId> {
    if !neural_artifact::safe_id(name) {
        return Err(anyhow!(
            "A name may hold ASCII letters, digits, '-' and '_', at most 95 characters."
        ));
    }
    Ok(ArtifactId::parse(&scope(
        SUBJECT,
        &format!("{prefix}{name}"),
    ))?)
}

pub(crate) fn model_id(name: &str) -> Result<ArtifactId> {
    scoped("", name)
}

pub(crate) fn checkpoint_id(job: &str) -> Result<ArtifactId> {
    scoped("ckpt.", job)
}

pub(crate) fn optimizer_id(job: &str) -> Result<ArtifactId> {
    scoped("opt.", job)
}

/// The newest version of `id`, if it is stored.
pub(crate) fn latest(store: &dyn ArtifactStore, id: &ArtifactId) -> Result<Option<u32>> {
    match store.latest(id) {
        Ok(entry) => Ok(Some(entry.reference.version)),
        Err(SessionError::NotFound) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn open(
    store: &dyn ArtifactStore,
    id: &ArtifactId,
    version: u32,
) -> Result<Box<dyn Read + Send>> {
    Ok(store.open(id, version)?.reader)
}

/// The newest file of the model `name`, if it is stored.
pub(crate) fn read(store: &dyn ArtifactStore, name: &str) -> Result<Option<Vec<u8>>> {
    let id = model_id(name)?;
    let Some(version) = latest(store, &id)? else {
        return Ok(None);
    };
    let mut bytes = Vec::new();
    open(store, &id, version)?.read_to_end(&mut bytes)?;
    Ok(Some(bytes))
}

/// The store's writer, for code that writes to a sink.
pub(crate) struct Sink(Box<dyn ArtifactWriter>);

impl Write for Sink {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.write(bytes).map_err(std::io::Error::other)?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Store what `write` writes as `version` of `id`, or nothing.
pub(crate) fn put(
    store: &dyn ArtifactStore,
    id: &ArtifactId,
    version: u32,
    write: impl FnOnce(&mut BufWriter<Sink>) -> Result<()>,
) -> Result<()> {
    let mut sink = BufWriter::new(Sink(store.begin(id, version)?));
    write(&mut sink)?;
    let Sink(writer) = sink.into_inner().map_err(|error| error.into_error())?;
    writer.commit()?;
    Ok(())
}

/// Store `bytes` as the next version of the model `name` and say which it is.
/// The caller holds the model's claim.
pub(crate) fn add_version(store: &dyn ArtifactStore, name: &str, bytes: &[u8]) -> Result<u32> {
    let id = model_id(name)?;
    let version = latest(store, &id)?
        .unwrap_or(0)
        .checked_add(1)
        .context("This model has no version left.")?;
    put(store, &id, version, |sink| Ok(sink.write_all(bytes)?))?;
    Ok(version)
}

/// Check a model file of any type completely and describe it.
pub(crate) fn inspect(bytes: &[u8]) -> Result<Info> {
    let (_, header) = SafeTensors::read_metadata(bytes).context("Not a model file.")?;
    let holds = |key: &str| {
        header
            .metadata()
            .as_ref()
            .is_some_and(|m| m.contains_key(key))
    };
    let info = if holds(neural_artifact::MANIFEST_KEY) {
        let manifest = neural_artifact::validate(bytes, None)?;
        let config = manifest.config;
        Info {
            model_id: manifest.model_id,
            model_type: ModelType::Transformer,
            parameter_count: manifest.parameter_count,
            trained: manifest.decode_scale.is_some(),
            training: json!({
                "sample_rate": config.sample_rate, "layers": config.layers,
                "hidden_size": config.hidden_size,
            }),
        }
    } else if holds(spectral::MANIFEST_KEY) {
        let (model_id, model) = spectral::Model::load(bytes)?;
        Info {
            model_id,
            model_type: ModelType::Spectral,
            parameter_count: model.parameter_count(),
            trained: model.frames_learned > 0,
            training: json!({"sample_rate": spectral::SAMPLE_RATE, "frames": model.frames_learned}),
        }
    } else {
        return Err(anyhow!("Not a model file of a known type."));
    };
    // The name inside an uploaded file becomes its id.
    model_id(&info.model_id)?;
    Ok(info)
}

/// Every stored model that passes its check, by name.
pub(crate) fn list(store: &dyn ArtifactStore) -> Result<Vec<Value>> {
    let prefix = scope(SUBJECT, "");
    let mut newest = BTreeMap::new();
    // Ordered by id and version, so the last one of a name stays.
    for entry in store.list(&prefix)? {
        if let Some(name) = entry.reference.id.as_str().strip_prefix(&prefix) {
            if neural_artifact::safe_id(name) {
                newest.insert(name.to_owned(), entry.reference.version);
            }
        }
    }
    let mut models = Vec::new();
    for name in newest.into_keys() {
        // One that was deleted meanwhile, or does not pass, is left out.
        let Ok(Some(bytes)) = read(store, &name) else {
            continue;
        };
        let Ok(mut info) = inspect(&bytes) else {
            continue;
        };
        info.model_id = name;
        models.push(serde_json::to_value(info)?);
    }
    Ok(models)
}

/// The same model file with `name` in every manifest of its metadata.
fn renamed(bytes: &[u8], name: &str) -> Result<Vec<u8>> {
    let (_, header) = SafeTensors::read_metadata(bytes).context("Not a model file.")?;
    let mut metadata = header
        .metadata()
        .clone()
        .ok_or_else(|| anyhow!("Not a model file."))?;
    for value in metadata.values_mut() {
        if let Ok(Value::Object(mut manifest)) = serde_json::from_str(value) {
            manifest.insert("model_id".into(), json!(name));
            *value = serde_json::to_string(&manifest)?;
        }
    }
    let tensors = SafeTensors::deserialize(bytes).context("Not a model file.")?;
    Ok(safetensors::serialize(tensors.tensors(), Some(metadata))?)
}

/// What became of a new model. A stored one is never overwritten.
#[derive(Debug, PartialEq)]
pub(crate) enum Added {
    Stored(String),
    /// A model of that name is stored.
    Taken,
    /// Something is writing a model of that name.
    Busy(Claim),
}

/// Store the first version of the model `name`.
fn create(store: &dyn ArtifactStore, name: &str, bytes: &[u8]) -> Result<Added> {
    let id = model_id(name)?;
    let _lease = match Lease::acquire([Claim::Model(name.to_owned())]) {
        Ok(lease) => lease,
        Err(taken) => return Ok(Added::Busy(taken)),
    };
    if latest(store, &id)?.is_some() {
        return Ok(Added::Taken);
    }
    put(store, &id, 1, |sink| Ok(sink.write_all(bytes)?))?;
    Ok(Added::Stored(name.to_owned()))
}

/// Store a model file from outside under the name it carries.
pub(crate) fn add(store: &dyn ArtifactStore, bytes: &[u8]) -> Result<Added> {
    let name = inspect(bytes)?.model_id;
    create(store, &name, bytes)
}

/// Copy a model under a new name.
pub(crate) fn copy(store: &dyn ArtifactStore, from: &str, to: &str) -> Result<Added> {
    let bytes = read(store, from)?.context("No such model.")?;
    create(store, to, &renamed(&bytes, to)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator_architecture::GeneratorConfig;
    use crate::jobs::{test_jobs, Jobs};
    use std::{path::PathBuf, sync::Arc};

    fn store(name: &str) -> (PathBuf, Jobs, Arc<dyn ArtifactStore>) {
        let root = std::env::temp_dir().join(format!("model-store-{name}-{}", std::process::id()));
        let jobs = test_jobs(&root);
        let store = jobs.artifacts();
        (root, jobs, store)
    }

    fn stored(name: &str) -> Added {
        Added::Stored(name.to_owned())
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

    fn transformer(name: &str) -> Vec<u8> {
        neural_artifact::initialize(name, small_config(), 7)
            .unwrap()
            .1
    }

    #[test]
    fn every_type_is_saved_copied_loaded_and_deleted_the_same_way() {
        let (root, _jobs, store) = store("all");
        let store = store.as_ref();
        assert_eq!(
            create(store, "transformer-a", &transformer("transformer-a")).unwrap(),
            stored("transformer-a")
        );
        let spectral = spectral::Model::default().save("spectral-a").unwrap();
        assert_eq!(add(store, &spectral).unwrap(), stored("spectral-a"));
        assert_eq!(add(store, &spectral).unwrap(), Added::Taken);

        for (from, to) in [
            ("transformer-a", "transformer-b"),
            ("spectral-a", "spectral-b"),
        ] {
            assert_eq!(copy(store, from, to).unwrap(), stored(to));
            assert_eq!(copy(store, from, to).unwrap(), Added::Taken);
            let bytes = read(store, to).unwrap().unwrap();
            assert_eq!(inspect(&bytes).unwrap().model_id, to);
        }
        assert_eq!(list(store).unwrap().len(), 4);
        // The training library loads the renamed copy too.
        let exported = read(store, "transformer-b").unwrap().unwrap();
        let loaded = hmmly_ml_audio::artifact::load(exported.as_slice()).unwrap();
        assert_eq!(loaded.model_id(), "transformer-b");

        store.delete(&model_id("transformer-b").unwrap()).unwrap();
        assert!(read(store, "transformer-b").unwrap().is_none());
        assert_eq!(add(store, &exported).unwrap(), stored("transformer-b"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_newest_version_is_the_model_and_jobs_files_are_none() {
        let (root, _jobs, store) = store("versions");
        let store = store.as_ref();
        let first = transformer("m");
        assert_eq!(create(store, "m", &first).unwrap(), stored("m"));
        assert!(!inspect(&first).unwrap().trained);
        // What the training library saves says so itself.
        let mut trained = Vec::new();
        hmmly_ml_audio::artifact::load(first.as_slice())
            .unwrap()
            .save(&mut trained)
            .unwrap();
        assert!(inspect(&trained).unwrap().trained);

        assert_eq!(add_version(store, "m", &trained).unwrap(), 2);
        put(store, &checkpoint_id("job").unwrap(), 5, |sink| {
            Ok(sink.write_all(&first)?)
        })
        .unwrap();
        let listed = list(store).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0]["trained"], true);
        assert_eq!(read(store, "m").unwrap().unwrap(), trained);
        // A copy stays trained.
        assert_eq!(copy(store, "m", "n").unwrap(), stored("n"));
        assert!(
            inspect(&read(store, "n").unwrap().unwrap())
                .unwrap()
                .trained
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_name_is_only_letters_digits_and_dashes() {
        let (root, _jobs, store) = store("names");
        let store = store.as_ref();
        for name in ["../secret", "..", "a/b", "ckpt.job", "", &"x".repeat(96)] {
            assert!(model_id(name).is_err(), "{name}");
            assert!(read(store, name).is_err());
            assert!(copy(store, name, "copy").is_err());
        }
        // The longest names still make ids.
        assert!(model_id(&"x".repeat(95)).is_ok());
        assert!(checkpoint_id(&"x".repeat(crate::jobs::MAX_NAME_BYTES)).is_ok());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_model_being_written_is_not_added() {
        let (root, _jobs, store) = store("busy");
        let store = store.as_ref();
        let spectral = spectral::Model::default().save("written").unwrap();
        let claim = Claim::Model("written".to_owned());
        let lease = Lease::acquire([claim.clone()]).unwrap();
        assert_eq!(add(store, &spectral).unwrap(), Added::Busy(claim));
        assert!(list(store).unwrap().is_empty());
        drop(lease);
        assert_eq!(add(store, &spectral).unwrap(), stored("written"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn other_files_and_names_are_refused() {
        let (root, _jobs, store) = store("refused");
        let store = store.as_ref();
        assert!(add(store, b"not a model").is_err());
        let outside = spectral::Model::default().save("../outside").unwrap();
        assert!(add(store, &outside).is_err());
        assert!(list(store).unwrap().is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }
}
