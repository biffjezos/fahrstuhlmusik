//! Every model, of any type, is one artifact in hmmly-ml's store under its
//! name, one version for each time it was written. A training job's checkpoint
//! and optimizer state are artifacts too. Only `inspect` looks at what type a
//! model file holds.
use crate::claims::{Claim, Lease};
use crate::http::SUBJECT;
use anyhow::{anyhow, Context, Result};
use hmmly_ml_audio::{
    artifact::{self, ModelInfo},
    config::{GeneratorConfig, Precision},
    spectral::SAMPLE_RATE as SPECTRAL_SAMPLE_RATE,
};
use hmmly_ml_server::scope;
use hmmly_ml_session::{ArtifactId, ArtifactStore, ArtifactWriter, SessionError};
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

/// Largest model file that is stored or read.
const MAX_MODEL_BYTES: u64 = 512 * 1024 * 1024;

/// The one rule for model and job IDs, which become file names and artifact ids.
pub(crate) fn safe_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 95
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// An artifact id of the server's one user. A job's files have a dot in their
/// name, which no model name can hold.
fn scoped(prefix: &str, name: &str) -> Result<ArtifactId> {
    if !safe_id(name) {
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

const CHECKPOINT_PREFIX: &str = "ckpt.";

/// The name a job's checkpoints are stored under, which the page downloads.
pub(crate) fn checkpoint_name(job: &str) -> String {
    format!("{CHECKPOINT_PREFIX}{job}")
}

pub(crate) fn checkpoint_id(job: &str) -> Result<ArtifactId> {
    scoped(CHECKPOINT_PREFIX, job)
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
    let reader = newest(
        || latest(store, &id),
        |version| match store.open(&id, version) {
            Ok(artifact) => Ok(Some(artifact.reader)),
            Err(SessionError::NotFound) => Ok(None),
            Err(error) => Err(error.into()),
        },
    )?;
    let Some(mut reader) = reader else {
        return Ok(None);
    };
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    Ok(Some(bytes))
}

/// Opens the newest version. A writer may store a newer one and drop it
/// between the two looks; then the newer one is opened.
fn newest<T>(
    mut latest: impl FnMut() -> Result<Option<u32>>,
    mut open: impl FnMut(u32) -> Result<Option<T>>,
) -> Result<Option<T>> {
    let mut version = latest()?;
    while let Some(current) = version {
        if let Some(found) = open(current)? {
            return Ok(Some(found));
        }
        version = latest()?;
        if version == Some(current) {
            return Err(anyhow!("A stored version cannot be opened."));
        }
    }
    Ok(None)
}

/// Removes every version of `id` but `version`.
pub(crate) fn keep_only(store: &dyn ArtifactStore, id: &ArtifactId, version: u32) -> Result<()> {
    for entry in store.list(id.as_str())? {
        if entry.reference.id == *id && entry.reference.version != version {
            match store.delete_version(id, entry.reference.version) {
                Ok(()) | Err(SessionError::NotFound) => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    Ok(())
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

/// Check a model file of any type completely: its size, its contents and that
/// a Transformer holds float32 weights.
fn checked(bytes: &[u8]) -> Result<ModelInfo> {
    if bytes.len() as u64 > MAX_MODEL_BYTES {
        return Err(anyhow!("The model file is too large."));
    }
    let info = artifact::inspect(bytes).context("Not a model file of a known type.")?;
    if matches!(&info, ModelInfo::Transformer { config, .. } if config.precision != Precision::Float32)
    {
        return Err(anyhow!("A Transformer model must hold float32 weights."));
    }
    Ok(info)
}

/// Check a model file and describe it.
pub(crate) fn inspect(bytes: &[u8]) -> Result<Info> {
    let info = match checked(bytes)? {
        ModelInfo::Transformer {
            model_id,
            config,
            parameter_count,
            trained,
        } => Info {
            model_id,
            model_type: ModelType::Transformer,
            parameter_count,
            trained,
            training: json!({
                "sample_rate": config.sample_rate, "layers": config.layers,
                "hidden_size": config.hidden_size,
            }),
        },
        ModelInfo::Spectral {
            model_id,
            frames_learned,
            parameter_count,
            trained,
            ..
        } => Info {
            model_id,
            model_type: ModelType::Spectral,
            parameter_count,
            trained,
            training: json!({"sample_rate": SPECTRAL_SAMPLE_RATE, "frames": frames_learned}),
        },
    };
    // The name inside an uploaded file becomes its id.
    model_id(&info.model_id)?;
    Ok(info)
}

/// The name and configuration of a Transformer model file, checked completely.
pub(crate) fn transformer(bytes: &[u8]) -> Result<(String, GeneratorConfig)> {
    match checked(bytes)? {
        ModelInfo::Transformer {
            model_id, config, ..
        } => Ok((model_id, config)),
        ModelInfo::Spectral { .. } => Err(anyhow!("This is not a Transformer model.")),
    }
}

/// Every stored model that passes its check, by name.
pub(crate) fn list(store: &dyn ArtifactStore) -> Result<Vec<Value>> {
    let prefix = scope(SUBJECT, "");
    let mut newest = BTreeMap::new();
    // Ordered by id and version, so the last one of a name stays.
    for entry in store.list(&prefix)? {
        if let Some(name) = entry.reference.id.as_str().strip_prefix(&prefix) {
            if safe_id(name) {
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

/// What became of a new model. A stored one is never overwritten.
#[derive(Debug, PartialEq)]
pub(crate) enum Added {
    Stored(String),
    /// A model of that name is stored.
    Taken,
    /// Something is writing a model of that name.
    Busy(Claim),
}

/// Store the first version of the model `name`, as `write` writes it.
fn create(
    store: &dyn ArtifactStore,
    name: &str,
    write: impl FnOnce(&mut BufWriter<Sink>) -> Result<()>,
) -> Result<Added> {
    let id = model_id(name)?;
    let _lease = match Lease::acquire([Claim::Model(name.to_owned())]) {
        Ok(lease) => lease,
        Err(taken) => return Ok(Added::Busy(taken)),
    };
    if latest(store, &id)?.is_some() {
        return Ok(Added::Taken);
    }
    put(store, &id, 1, write)?;
    Ok(Added::Stored(name.to_owned()))
}

/// Store a model file from outside under the name it carries.
pub(crate) fn add(store: &dyn ArtifactStore, bytes: &[u8]) -> Result<Added> {
    let name = inspect(bytes)?.model_id;
    create(store, &name, |sink| Ok(sink.write_all(bytes)?))
}

/// Copy a model under a new name.
pub(crate) fn copy(store: &dyn ArtifactStore, from: &str, to: &str) -> Result<Added> {
    let bytes = read(store, from)?.context("No such model.")?;
    checked(&bytes)?;
    create(store, to, |sink| {
        Ok(artifact::rename(bytes.as_slice(), sink, to)?)
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::jobs::{test_jobs, Jobs};
    use hmmly_ml_audio::spectral::Model;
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

    /// The file of a new Transformer model.
    pub(crate) fn model_file(name: &str, config: GeneratorConfig, seed: u64) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        artifact::MusicTransformer::initialize(name, config, seed)?.save(&mut bytes)?;
        Ok(bytes)
    }

    /// The file of a new Spectral model.
    fn spectral_file(name: &str) -> Vec<u8> {
        let mut bytes = Vec::new();
        Model::new(name, 513).unwrap().save(&mut bytes).unwrap();
        bytes
    }

    /// The same file with another name of the same length, unchecked.
    fn renamed_in_place(mut bytes: Vec<u8>, from: &str, to: &str) -> Vec<u8> {
        let at = bytes
            .windows(from.len())
            .position(|window| window == from.as_bytes())
            .unwrap();
        bytes[at..at + to.len()].copy_from_slice(to.as_bytes());
        bytes
    }

    fn create_bytes(store: &dyn ArtifactStore, name: &str, bytes: &[u8]) -> Added {
        create(store, name, |sink| Ok(sink.write_all(bytes)?)).unwrap()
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
            ..crate::capabilities::example_config()
        }
    }

    fn transformer(name: &str) -> Vec<u8> {
        model_file(name, small_config(), 7).unwrap()
    }

    #[test]
    fn every_type_is_saved_copied_loaded_and_deleted_the_same_way() {
        let (root, _jobs, store) = store("all");
        let store = store.as_ref();
        assert_eq!(
            create_bytes(store, "transformer-a", &transformer("transformer-a")),
            stored("transformer-a")
        );
        let spectral = spectral_file("spectral-a");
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
    fn a_version_dropped_while_opening_it_gives_the_newer_one() {
        let versions = std::cell::Cell::new(1);
        let opened = newest(
            || Ok(Some(versions.get())),
            |version| {
                // A writer replaces the first version before it is opened.
                versions.set(2);
                Ok((version == 2).then_some(version))
            },
        );
        assert_eq!(opened.unwrap(), Some(2));
        let gone = newest::<u32>(|| Ok(None), |_| Ok(None));
        assert_eq!(gone.unwrap(), None);
        assert!(newest::<u32>(|| Ok(Some(1)), |_| Ok(None)).is_err());
    }

    #[test]
    fn only_the_kept_version_stays() {
        let (root, _jobs, store) = store("keep-only");
        let store = store.as_ref();
        for name in ["job", "job2"] {
            for version in [1, 3, 4] {
                put(store, &optimizer_id(name).unwrap(), version, |sink| {
                    Ok(sink.write_all(b"state")?)
                })
                .unwrap();
            }
        }
        keep_only(store, &optimizer_id("job").unwrap(), 3).unwrap();
        let left = |name| {
            store
                .list(optimizer_id(name).unwrap().as_str())
                .unwrap()
                .into_iter()
                .filter(|e| e.reference.id == optimizer_id(name).unwrap())
                .map(|e| e.reference.version)
                .collect::<Vec<_>>()
        };
        assert_eq!(left("job"), [3]);
        assert_eq!(left("job2"), [1, 3, 4]);
        let id = checkpoint_id("job").unwrap();
        assert!(id.as_str().ends_with(&checkpoint_name("job")));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_newest_version_is_the_model_and_jobs_files_are_none() {
        let (root, _jobs, store) = store("versions");
        let store = store.as_ref();
        let first = transformer("m");
        assert_eq!(create_bytes(store, "m", &first), stored("m"));
        assert!(!inspect(&first).unwrap().trained);
        // Training gives a model its decode scale, and the file then says so.
        let mut model = hmmly_ml_audio::artifact::load(first.as_slice()).unwrap();
        model.set_decode_scale(0.2).unwrap();
        let mut trained = Vec::new();
        model.save(&mut trained).unwrap();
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
        let spectral = spectral_file("written");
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
        let outside = renamed_in_place(spectral_file("xx_outside"), "xx_outside", "../outside");
        assert!(add(store, &outside).is_err());
        assert!(list(store).unwrap().is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }
}
