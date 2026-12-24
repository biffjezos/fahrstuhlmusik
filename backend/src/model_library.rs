//! Persistent, non-destructive storage for versioned model artifacts.
use crate::model_registry::{ModelArtifact, ModelRegistry};
use anyhow::{anyhow, Context, Result};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub struct ModelLibrary {
    root: PathBuf,
}

impl ModelLibrary {
    pub fn new(data_dir: impl AsRef<Path>) -> Self {
        Self {
            root: data_dir.as_ref().join("models"),
        }
    }

    fn artifact_path(&self, id: &str) -> Result<PathBuf> {
        if id.is_empty()
            || id.len() > 128
            || !id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
            || id == "."
            || id == ".."
        {
            return Err(anyhow!("Invalid model ID."));
        }
        Ok(self.root.join(format!("{id}.json")))
    }

    pub fn import_new(&self, artifact: &ModelArtifact, registry: &ModelRegistry) -> Result<()> {
        registry
            .validate_artifact(artifact)
            .map_err(|e| anyhow!(e))?;
        let path = self.artifact_path(&artifact.model_id)?;
        fs::create_dir_all(&self.root).context("Could not create model library directory")?;
        if path.exists() {
            return Err(anyhow!(
                "A model with ID '{}' already exists; import never overwrites existing models.",
                artifact.model_id
            ));
        }
        let bytes = serde_json::to_vec_pretty(artifact)?;
        let temp = self.root.join(format!(
            ".{}.{}.{}.tmp",
            artifact.model_id,
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        // create_new prevents concurrent imports from sharing a temporary file.
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        use std::io::Write;
        if let Err(error) = file.write_all(&bytes).and_then(|_| file.sync_all()) {
            let _ = fs::remove_file(&temp);
            return Err(error.into());
        }
        drop(file);
        // Hard-link creation is atomic and fails if the destination already exists.
        if let Err(error) = fs::hard_link(&temp, &path) {
            let _ = fs::remove_file(&temp);
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                return Err(anyhow!(
                    "A model with ID '{}' already exists; import never overwrites existing models.",
                    artifact.model_id
                ));
            }
            return Err(error).context("Could not commit imported model");
        }
        fs::remove_file(&temp)?;
        Ok(())
    }

    /// Persist the currently active artifact. This is intentionally separate from import_new:
    /// imports are create-only, while training is allowed to update its own active model.
    pub fn save_or_update(&self, artifact: &ModelArtifact, registry: &ModelRegistry) -> Result<()> {
        registry
            .validate_artifact(artifact)
            .map_err(|e| anyhow!(e))?;
        let path = self.artifact_path(&artifact.model_id)?;
        fs::create_dir_all(&self.root)?;
        let bytes = serde_json::to_vec_pretty(artifact)?;
        let temp = self.root.join(format!(
            ".{}.{}.{}.update.tmp",
            artifact.model_id,
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        use std::io::Write;
        if let Err(error) = file.write_all(&bytes).and_then(|_| file.sync_all()) {
            let _ = fs::remove_file(&temp);
            return Err(error.into());
        }
        drop(file);
        let commit_result = if path.exists() {
            fs::rename(&temp, &path)
        } else {
            // Create-only commit for a new ID: never replace an artifact imported concurrently.
            fs::hard_link(&temp, &path).and_then(|_| fs::remove_file(&temp))
        };
        if let Err(error) = commit_result {
            let _ = fs::remove_file(&temp);
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                return Err(anyhow!(
                    "A model with an existing ID cannot be overwritten by this operation."
                ));
            }
            return Err(error).context("Could not save active model");
        }
        Ok(())
    }

    pub fn contains(&self, id: &str) -> Result<bool> {
        Ok(self.artifact_path(id)?.exists())
    }

    pub fn get(&self, id: &str, registry: &ModelRegistry) -> Result<ModelArtifact> {
        let path = self.artifact_path(id)?;
        let bytes = fs::read(&path).with_context(|| format!("Could not read model '{id}'"))?;
        let artifact: ModelArtifact = serde_json::from_slice(&bytes)?;
        registry
            .validate_artifact(&artifact)
            .map_err(|e| anyhow!(e))?;
        if artifact.model_id != id {
            return Err(anyhow!("Stored model ID does not match its filename."));
        }
        Ok(artifact)
    }

    /// Every stored model that still loads.
    pub fn list(&self, registry: &ModelRegistry) -> Result<Vec<ModelArtifact>> {
        let entries = match fs::read_dir(&self.root) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error.into()),
        };
        let mut models = Vec::new();
        for entry in entries {
            let path = entry?.path();
            let id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            if path.extension().is_some_and(|e| e == "json") {
                models.extend(self.get(id, registry).ok());
            }
        }
        Ok(models)
    }

    pub fn delete(&self, id: &str) -> Result<()> {
        let path = self.artifact_path(id)?;
        if !path.exists() {
            return Err(anyhow!("Model '{id}' was not found."));
        }
        fs::remove_file(path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_registry::{ModelType, TrainingMetadata, CURRENT_FORMAT_VERSION};
    use serde_json::json;

    fn artifact(id: &str) -> ModelArtifact {
        ModelArtifact {
            format_version: CURRENT_FORMAT_VERSION,
            model_id: id.into(),
            model_type: ModelType::Spectral,
            name: format!("Model {id}"),
            created_at: None,
            training: TrainingMetadata::default(),
            weights: json!({"version":1,"bins":2,"mean":[0.0,0.0],"transitions":[],"frames_learned":2}),
        }
    }
    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!(
            "fahrstuhl-model-library-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ))
    }
    #[test]
    fn stores_multiple_models_without_overwriting() {
        let dir = temp_dir();
        let _ = fs::remove_dir_all(&dir);
        let lib = ModelLibrary::new(&dir);
        let reg = ModelRegistry::default();
        lib.import_new(&artifact("one"), &reg).unwrap();
        lib.import_new(&artifact("two"), &reg).unwrap();
        assert!(lib.contains("one").unwrap() && lib.contains("two").unwrap());
        assert!(lib.import_new(&artifact("one"), &reg).is_err());
        assert_eq!(lib.get("one", &reg).unwrap().model_id, "one");
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn updating_active_model_does_not_change_other_library_entries() {
        let dir = temp_dir();
        let _ = fs::remove_dir_all(&dir);
        let lib = ModelLibrary::new(&dir);
        let reg = ModelRegistry::default();
        let first = artifact("one");
        let second = artifact("two");
        lib.import_new(&first, &reg).unwrap();
        lib.import_new(&second, &reg).unwrap();
        let mut updated = lib.get("one", &reg).unwrap();
        updated.name = "Renamed One".into();
        lib.save_or_update(&updated, &reg).unwrap();
        assert_eq!(lib.get("one", &reg).unwrap().name, "Renamed One");
        assert_eq!(lib.get("two", &reg).unwrap().name, "Model two");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_path_traversal_ids() {
        let dir = temp_dir();
        let lib = ModelLibrary::new(&dir);
        assert!(lib.get("../escape", &ModelRegistry::default()).is_err());
    }
    #[test]
    fn delete_removes_only_selected_model() {
        let dir = temp_dir();
        let _ = fs::remove_dir_all(&dir);
        let lib = ModelLibrary::new(&dir);
        let reg = ModelRegistry::default();
        lib.import_new(&artifact("one"), &reg).unwrap();
        lib.import_new(&artifact("two"), &reg).unwrap();
        lib.delete("one").unwrap();
        assert!(!lib.contains("one").unwrap() && lib.contains("two").unwrap());
        fs::remove_dir_all(dir).unwrap();
    }
}
