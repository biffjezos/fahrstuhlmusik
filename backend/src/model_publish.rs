//! `add-model`: puts a downloaded model into the model library folder.
//! A file above GitHub's 100 MB limit is split into parts; the app lists the
//! folder and joins them again.
use crate::model_store;
use anyhow::{anyhow, Context, Result};
use std::{fs, io::Read, path::Path};

const PART_BYTES: usize = 90 * 1024 * 1024;

pub const USAGE: &str = "usage: add-model <model.safetensors> [library folder, default: models]";

pub fn run(arguments: &[String]) -> Result<String> {
    let (source, folder) = match arguments {
        [source] => (source, "models"),
        [source, folder] => (source, folder.as_str()),
        _ => return Err(anyhow!(USAGE)),
    };
    add(Path::new(source), Path::new(folder), PART_BYTES)
}

fn add(source: &Path, folder: &Path, part_bytes: usize) -> Result<String> {
    // The same validation as an import: a file the server would refuse is not published.
    let bytes = fs::read(source).with_context(|| format!("Cannot read {}", source.display()))?;
    let id = model_store::inspect(&bytes)?.model_id;
    let whole = format!("{id}.safetensors");
    let prefix = format!("{whole}.part");
    for entry in
        fs::read_dir(folder).with_context(|| format!("Cannot read {}", folder.display()))?
    {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == whole || name.starts_with(&prefix) {
            fs::remove_file(entry.path())?;
        }
    }
    let size = fs::metadata(source)?.len();
    let mut input = fs::File::open(source)?;
    let mut parts = 0;
    loop {
        let mut chunk = Vec::new();
        input
            .by_ref()
            .take(part_bytes as u64)
            .read_to_end(&mut chunk)?;
        if chunk.is_empty() {
            break;
        }
        let name = if size <= part_bytes as u64 {
            whole.clone()
        } else {
            format!("{prefix}{parts:02}")
        };
        fs::write(folder.join(name), &chunk)?;
        parts += 1;
    }
    Ok(format!(
        "Added {id}: {parts} file(s), {size} bytes. Commit and push the models folder."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{generator_architecture::GeneratorConfig, neural_artifact};

    #[test]
    fn splits_a_valid_model_and_refuses_other_files() {
        let root = std::env::temp_dir().join(format!("add-model-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let library = root.join("library");
        fs::create_dir_all(&library).unwrap();
        let config = GeneratorConfig {
            layers: 2,
            hidden_size: 128,
            attention_heads: 8,
            feed_forward_size: 256,
            context_frames: 300,
            chunk_frames: 300,
            memory_tokens: 8,
            ..GeneratorConfig::example()
        };
        let bytes = neural_artifact::initialize("published", config, 7)
            .unwrap()
            .1;
        let source = &root.join("model.safetensors");
        fs::write(source, &bytes).unwrap();

        // Parts first, then whole: a re-publication leaves nothing of the old one.
        let third = fs::metadata(source).unwrap().len() as usize / 3;
        add(source, &library, third).unwrap();
        let mut names: Vec<_> = fs::read_dir(&library)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        names.sort();
        assert!(names.len() > 1);
        let joined: Vec<u8> = names
            .iter()
            .flat_map(|part| fs::read(part).unwrap())
            .collect();
        assert_eq!(joined, fs::read(source).unwrap());

        add(source, &library, joined.len()).unwrap();
        assert_eq!(fs::read_dir(&library).unwrap().count(), 1);
        assert_eq!(
            fs::read(library.join("published.safetensors")).unwrap(),
            joined
        );

        fs::write(root.join("junk.safetensors"), b"junk").unwrap();
        assert!(add(&root.join("junk.safetensors"), &library, 4096).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
