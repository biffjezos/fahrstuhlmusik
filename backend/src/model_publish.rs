//! `add-model`: puts a downloaded Full-Song model into the model library folder.
//! Files are split into parts below GitHub's 100 MB limit per file; the app
//! joins them again and checks the SHA-256.
use crate::neural_artifact;
use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, io::Read, path::Path};

const PART_BYTES: usize = 90 * 1024 * 1024;

pub const USAGE: &str = "usage: add-model <model.safetensors> <display name> [library folder, default: models]";

pub fn run(arguments: &[String]) -> Result<String> {
    let (source, name, folder) = match arguments {
        [source, name] => (source, name, "models"),
        [source, name, folder] => (source, name, folder.as_str()),
        _ => return Err(anyhow!(USAGE)),
    };
    add(Path::new(source), name, Path::new(folder), PART_BYTES)
}

fn add(source: &Path, name: &str, folder: &Path, part_bytes: usize) -> Result<String> {
    // The same validation as an import: a file the server would refuse is not published.
    let id = neural_artifact::validate(source, None)?.model_id;
    let index_path = folder.join("index.json");
    let mut index: Value = serde_json::from_slice(
        &fs::read(&index_path).with_context(|| format!("Cannot read {}", index_path.display()))?,
    )?;
    let models = index["models"].as_array_mut()
        .ok_or_else(|| anyhow!("{} has no \"models\" list", index_path.display()))?;

    let prefix = format!("{id}.safetensors.part");
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with(&prefix) {
            fs::remove_file(entry.path())?;
        }
    }
    let mut input = fs::File::open(source)?;
    let (mut digest, mut parts, mut size) = (Sha256::new(), Vec::new(), 0_u64);
    loop {
        let mut chunk = Vec::new();
        input.by_ref().take(part_bytes as u64).read_to_end(&mut chunk)?;
        if chunk.is_empty() {
            break;
        }
        let part = format!("{prefix}{:02}", parts.len());
        fs::write(folder.join(&part), &chunk)?;
        digest.update(&chunk);
        size += chunk.len() as u64;
        parts.push(part);
    }

    models.retain(|model| model["id"] != id.as_str());
    let count = parts.len();
    models.push(json!({"id": id, "name": name, "bytes": size,
        "sha256": format!("{:x}", digest.finalize()), "parts": parts}));
    fs::write(&index_path, serde_json::to_string_pretty(&index)? + "\n")?;
    Ok(format!("Added {id}: {count} part(s), {size} bytes. Commit and push the models folder."))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator_architecture::GeneratorConfig;

    #[test]
    fn splits_a_valid_model_and_refuses_other_files() {
        let root = std::env::temp_dir().join(format!("add-model-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let library = root.join("library");
        fs::create_dir_all(&library).unwrap();
        fs::write(library.join("index.json"), "{\"models\": []}").unwrap();
        let config = GeneratorConfig {
            layers: 2, hidden_size: 128, attention_heads: 8, feed_forward_size: 256,
            context_frames: 300, chunk_frames: 300, memory_tokens: 8, ..GeneratorConfig::default()
        };
        let receipt = neural_artifact::initialize(&root.join("data"), "published", config, 7).unwrap();
        let source = Path::new(&receipt.artifact_path);

        // Twice, so a re-publication replaces the entry instead of adding one.
        add(source, "First", &library, 4096).unwrap();
        add(source, "Second", &library, 4096).unwrap();

        let index: Value = serde_json::from_slice(&fs::read(library.join("index.json")).unwrap()).unwrap();
        assert_eq!(index["models"].as_array().unwrap().len(), 1);
        let entry = &index["models"][0];
        assert_eq!(entry["name"], "Second");
        let joined: Vec<u8> = entry["parts"].as_array().unwrap().iter()
            .flat_map(|part| fs::read(library.join(part.as_str().unwrap())).unwrap())
            .collect();
        assert!(entry["parts"].as_array().unwrap().len() > 1);
        assert_eq!(joined, fs::read(source).unwrap());
        assert_eq!(entry["sha256"], format!("{:x}", Sha256::digest(&joined)));

        fs::write(root.join("junk.safetensors"), b"junk").unwrap();
        assert!(add(&root.join("junk.safetensors"), "Junk", &library, 4096).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
