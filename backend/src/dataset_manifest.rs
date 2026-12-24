//! Versioned, rights-aware dataset manifest contract for future neural training.
//!
//! This validates metadata only; it does not decode audio or verify ownership.
//! Rights declarations are user attestations and must be reviewed before training.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

pub const DATASET_MANIFEST_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSplit {
    Train,
    Validation,
    Test,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DatasetItem {
    pub item_id: String,
    /// SHA-256 of the original source audio, lowercase or uppercase hex.
    pub audio_sha256: String,
    pub duration_ms: u64,
    pub sample_rate: u32,
    pub channels: u16,
    pub split: DatasetSplit,
    /// Human-readable source and chain-of-custody description.
    pub provenance: String,
    /// License identifier or a concise description of documented permission.
    pub rights_basis: String,
    #[serde(default)]
    pub metadata: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DatasetManifest {
    pub manifest_version: u32,
    pub dataset_id: String,
    pub description: String,
    pub items: Vec<DatasetItem>,
}

impl DatasetManifest {
    /// Keep the items already stored for this dataset. An item ID cannot be
    /// reused for different audio.
    pub fn add_stored_items(&mut self, stored: DatasetManifest) -> Result<(), String> {
        for old in stored.items {
            match self.items.iter().find(|item| item.item_id == old.item_id) {
                None => self.items.push(old),
                Some(new) if new.audio_sha256.eq_ignore_ascii_case(&old.audio_sha256) => {}
                Some(_) => return Err(format!("Item ID '{}' already belongs to different audio in this dataset. Rename the new item.", old.item_id)),
            }
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.manifest_version != DATASET_MANIFEST_VERSION {
            return Err(format!(
                "Unsupported dataset manifest version {} (supported: {}).",
                self.manifest_version, DATASET_MANIFEST_VERSION
            ));
        }
        if !valid_identifier(&self.dataset_id) {
            return Err("Dataset ID must be 1..128 ASCII letters, digits, '-' '_' or '.'.".into());
        }
        if self.description.trim().is_empty() {
            return Err("Dataset description must not be empty.".into());
        }
        if self.items.is_empty() {
            return Err("Dataset must contain at least one audio item.".into());
        }

        let mut ids = HashSet::new();
        let mut hashes = HashMap::<String, DatasetSplit>::new();
        let mut artist_splits = HashMap::<String, DatasetSplit>::new();
        let mut splits = HashSet::new();

        for item in &self.items {
            if !valid_identifier(&item.item_id) {
                return Err(format!("Invalid dataset item ID '{}'.", item.item_id));
            }
            if !ids.insert(item.item_id.as_str()) {
                return Err(format!("Duplicate dataset item ID '{}'.", item.item_id));
            }
            if item.audio_sha256.len() != 64
                || !item.audio_sha256.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return Err(format!(
                    "Item '{}' has an invalid SHA-256 digest.",
                    item.item_id
                ));
            }
            let digest = item.audio_sha256.to_ascii_lowercase();
            if let Some(previous_split) = hashes.insert(digest, item.split) {
                if previous_split != item.split {
                    return Err(format!(
                        "Duplicate audio content appears in multiple splits (item '{}').",
                        item.item_id
                    ));
                }
            }
            if let Some(artist_id) = item.metadata.get("artist_id") {
                let normalized_artist_id = artist_id.trim().to_lowercase();
                if !normalized_artist_id.is_empty() {
                    if let Some(previous_split) =
                        artist_splits.insert(normalized_artist_id, item.split)
                    {
                        if previous_split != item.split {
                            return Err(format!(
                                "Artist appears in multiple dataset splits (item '{}'); keep each artist in one split.",
                                item.item_id
                            ));
                        }
                    }
                }
            }
            if item.duration_ms == 0 || item.duration_ms > 60 * 60 * 1000 {
                return Err(format!(
                    "Item '{}' duration must be in 1..3600000 ms.",
                    item.item_id
                ));
            }
            if !(8000..=192000).contains(&item.sample_rate) {
                return Err(format!(
                    "Item '{}' sample rate is outside 8000..192000 Hz.",
                    item.item_id
                ));
            }
            if !(1..=2).contains(&item.channels) {
                return Err(format!(
                    "Item '{}' channel count must be 1 or 2.",
                    item.item_id
                ));
            }
            if item.provenance.trim().is_empty() {
                return Err(format!(
                    "Item '{}' is missing source provenance.",
                    item.item_id
                ));
            }
            if item.rights_basis.trim().is_empty() {
                return Err(format!(
                    "Item '{}' is missing its rights/license basis.",
                    item.item_id
                ));
            }
            splits.insert(item.split);
        }

        // Ingestion is useful before a dataset is large enough for a leakage-resistant
        // train/validation/test split. Split completeness is enforced only at training time.
        Ok(())
    }

    pub fn validate_for_training(&self) -> Result<(), String> {
        self.validate()?;
        let mut splits = HashSet::new();
        let mut groups = HashSet::new();
        for item in &self.items {
            splits.insert(item.split);
            let group = item
                .metadata
                .get("artist_id")
                .map(|value| value.trim().to_lowercase())
                .filter(|value| !value.is_empty())
                .map(|value| format!("artist:{value}"))
                .unwrap_or_else(|| format!("audio:{}", item.audio_sha256.to_ascii_lowercase()));
            groups.insert(group);
        }
        for required in [
            DatasetSplit::Train,
            DatasetSplit::Validation,
            DatasetSplit::Test,
        ] {
            if !splits.contains(&required) {
                return Err(format!("Training requires train, validation and test splits. Dataset is missing the {:?} split. At least three independent artist/audio groups are needed; you can upload fewer files now and add more before training.", required));
            }
        }
        if groups.len() < 3 {
            return Err("Training requires at least three independent artist/audio groups to populate train, validation and test without leakage. Your files are safely uploaded; add recordings from more artists before starting training.".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilenameKind {
    Track,
    Album,
}

/// Extract descriptive training metadata from the common "artist - title" filename form.
/// This deliberately does not create artist_id: display names are not stable identities.
pub fn parse_filename_metadata(
    filename: &str,
    kind: FilenameKind,
) -> Result<HashMap<String, String>, String> {
    let normalized = filename.trim().replace('\\', "/");
    let basename = normalized.rsplit('/').next().unwrap_or(&normalized);
    let stem = basename
        .rsplit_once('.')
        .filter(|(stem, ext)| !stem.is_empty() && !ext.is_empty())
        .map(|(stem, _)| stem)
        .unwrap_or(basename)
        .trim();
    let (artist, mut title) = stem
        .split_once(" - ")
        .ok_or_else(|| "Filename must use the 'artist - title' format.".to_string())?;
    let artist = artist.trim();
    title = title.trim();
    if artist.is_empty() || title.is_empty() {
        return Err("Filename artist and title must both be non-empty.".into());
    }

    let mut metadata = HashMap::new();
    metadata.insert("artist_name".into(), artist.to_string());

    if let Some(open) = title.rfind('(') {
        if title.ends_with(')') {
            let suffix = title[open + 1..title.len() - 1].trim();
            if suffix.len() == 4 && suffix.bytes().all(|b| b.is_ascii_digit()) {
                metadata.insert("release_year".into(), suffix.to_string());
                title = title[..open].trim();
            } else if kind == FilenameKind::Track && !suffix.is_empty() {
                metadata.insert("track_version".into(), suffix.to_string());
                title = title[..open].trim();
            } else if kind == FilenameKind::Album
                && !suffix.is_empty()
                && is_variation_suffix(suffix)
            {
                metadata.insert("album_variation".into(), suffix.to_string());
                title = title[..open].trim();
            }
        }
    }

    if kind == FilenameKind::Album {
        if let Some((base, variation)) = strip_album_variation(title) {
            metadata.insert("album_variation".into(), variation.to_string());
            title = base.trim();
        }
        if title.is_empty() {
            return Err("Filename title must not be empty.".into());
        }
        metadata.insert("album_name".into(), title.to_string());
    } else {
        if title.is_empty() {
            return Err("Filename title must not be empty.".into());
        }
        metadata.insert("track_name".into(), title.to_string());
    }
    Ok(metadata)
}

fn is_variation_suffix(value: &str) -> bool {
    matches!(
        value.to_ascii_lowercase().as_str(),
        "remix"
            | "remastered"
            | "remaster"
            | "live"
            | "instrumental"
            | "deluxe"
            | "expanded"
            | "anniversary edition"
            | "radio edit"
            | "extended mix"
            | "alternate version"
    )
}

fn strip_album_variation(value: &str) -> Option<(&str, &str)> {
    let lower = value.to_ascii_lowercase();
    for suffix in [
        " anniversary edition",
        " extended mix",
        " alternate version",
        " remastered",
        " remix",
        " deluxe",
        " expanded",
        " live",
        " instrumental",
    ] {
        if lower.ends_with(suffix) && value.len() > suffix.len() {
            return Some((
                &value[..value.len() - suffix.len()],
                value[value.len() - suffix.len()..].trim(),
            ));
        }
    }
    None
}

/// Assign deterministic, leakage-resistant splits while keeping each artist group intact.
/// Uses seeded SHA-256 ordering and greedily balances item counts against the requested ratios.
/// Every split receives at least one independent group when at least three groups exist.
/// Items without an artist ID are grouped by their audio digest, so duplicate audio
/// cannot be assigned to different splits. At least three independent groups are required.
pub fn assign_splits(
    items: &mut [DatasetItem],
    seed: &str,
    train_ratio: f64,
    validation_ratio: f64,
    test_ratio: f64,
) -> Result<(), String> {
    if items.is_empty() || seed.trim().is_empty() {
        return Err("Split assignment requires items and a non-empty seed.".into());
    }
    let ratios = [train_ratio, validation_ratio, test_ratio];
    if ratios
        .iter()
        .any(|ratio| !ratio.is_finite() || *ratio <= 0.0)
        || (ratios.iter().sum::<f64>() - 1.0).abs() > 1e-6
    {
        return Err("Split ratios must be positive finite values summing to 1.".into());
    }

    let mut groups = HashMap::<String, Vec<usize>>::new();
    for (index, item) in items.iter().enumerate() {
        let key = item
            .metadata
            .get("artist_id")
            .map(|value| value.trim().to_lowercase())
            .filter(|value| !value.is_empty())
            .map(|value| format!("artist:{value}"))
            .unwrap_or_else(|| format!("audio:{}", item.audio_sha256.to_ascii_lowercase()));
        groups.entry(key).or_default().push(index);
    }
    if groups.len() < 3 {
        return Err("At least three independent artist/audio groups are required to populate train, validation, and test.".into());
    }

    let mut ordered: Vec<(String, Vec<usize>)> = groups.into_iter().collect();
    ordered.sort_by(|(key_a, indices_a), (key_b, indices_b)| {
        indices_b.len().cmp(&indices_a.len()).then_with(|| {
            let mut a = Sha256::new();
            a.update(seed.as_bytes());
            a.update(key_a.as_bytes());
            let mut b = Sha256::new();
            b.update(seed.as_bytes());
            b.update(key_b.as_bytes());
            a.finalize().cmp(&b.finalize())
        })
    });

    // Per split: its target size, what it holds so far and its name.
    let total = items.len() as f64;
    let mut splits = [
        (total * train_ratio, 0usize, DatasetSplit::Train),
        (total * validation_ratio, 0, DatasetSplit::Validation),
        (total * test_ratio, 0, DatasetSplit::Test),
    ];
    let mut assignments = vec![DatasetSplit::Train; items.len()];

    for (group_index, (_, indices)) in ordered.iter().enumerate() {
        // The first three groups fill the three splits; later groups go to
        // the split that is furthest below its target, the earlier one on a tie.
        let chosen = if group_index < 3 {
            splits.get_mut(group_index)
        } else {
            splits
                .iter_mut()
                .rev()
                .max_by(|a, b| (a.0 - a.1 as f64).total_cmp(&(b.0 - b.1 as f64)))
        };
        let Some((_, count, split)) = chosen else {
            continue;
        };
        for index in indices {
            if let Some(assignment) = assignments.get_mut(*index) {
                *assignment = *split;
            }
        }
        *count += indices.len();
    }

    for (item, split) in items.iter_mut().zip(assignments) {
        item.split = split;
    }
    Ok(())
}

fn valid_identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value != "."
        && value != ".."
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(id: &str, split: DatasetSplit, digit: char) -> DatasetItem {
        DatasetItem {
            item_id: id.into(),
            audio_sha256: digit.to_string().repeat(64),
            duration_ms: 180_000,
            sample_rate: 44_100,
            channels: 2,
            split,
            provenance: "Licensed source recording; source record archived.".into(),
            rights_basis: "CC BY 4.0".into(),
            metadata: HashMap::new(),
        }
    }

    fn manifest() -> DatasetManifest {
        DatasetManifest {
            manifest_version: DATASET_MANIFEST_VERSION,
            dataset_id: "fahrstuhlmusik-seed-v1".into(),
            description: "Rights-reviewed seed corpus".into(),
            items: vec![
                item("track-train", DatasetSplit::Train, 'a'),
                item("track-validation", DatasetSplit::Validation, 'b'),
                item("track-test", DatasetSplit::Test, 'c'),
            ],
        }
    }

    #[test]
    fn parses_track_filename_and_optional_version() {
        let parsed = parse_filename_metadata(
            "Massive Attack - Teardrop (Live Version).flac",
            FilenameKind::Track,
        )
        .unwrap();
        assert_eq!(parsed.get("artist_name").unwrap(), "Massive Attack");
        assert_eq!(parsed.get("track_name").unwrap(), "Teardrop");
        assert_eq!(parsed.get("track_version").unwrap(), "Live Version");
        assert!(!parsed.contains_key("artist_id"));
    }

    #[test]
    fn parses_album_filename_with_variation_and_year() {
        let parsed = parse_filename_metadata(
            "Portishead - Dummy Remastered (1994).wav",
            FilenameKind::Album,
        )
        .unwrap();
        assert_eq!(parsed.get("artist_name").unwrap(), "Portishead");
        assert_eq!(parsed.get("album_name").unwrap(), "Dummy");
        assert_eq!(parsed.get("album_variation").unwrap(), "Remastered");
        assert_eq!(parsed.get("release_year").unwrap(), "1994");
    }

    #[test]
    fn rejects_ambiguous_or_empty_filename_parts() {
        assert!(parse_filename_metadata("unknown-title.flac", FilenameKind::Track).is_err());
        assert!(parse_filename_metadata("Artist - .wav", FilenameKind::Track).is_err());
    }

    #[test]
    fn accepts_complete_rights_aware_manifest() {
        assert!(manifest().validate().is_ok());
    }

    #[test]
    fn rejects_missing_rights_or_provenance() {
        let mut value = manifest();
        value.items[0].rights_basis.clear();
        assert!(value.validate().unwrap_err().contains("rights/license"));
        let mut value = manifest();
        value.items[0].provenance.clear();
        assert!(value.validate().unwrap_err().contains("provenance"));
    }

    #[test]
    fn rejects_duplicate_audio_across_splits() {
        let mut value = manifest();
        value.items[1].audio_sha256 = value.items[0].audio_sha256.clone();
        assert!(value.validate().unwrap_err().contains("multiple splits"));
    }

    #[test]
    fn rejects_invalid_hash_and_missing_split() {
        let mut value = manifest();
        value.items[0].audio_sha256 = "not-a-hash".into();
        assert!(value.validate().unwrap_err().contains("SHA-256"));
        let mut value = manifest();
        value.items.pop();
        assert!(value.validate().is_ok());
        assert!(value
            .validate_for_training()
            .unwrap_err()
            .contains("test splits"));
    }

    #[test]
    fn rejects_artist_leakage_across_splits_case_insensitively() {
        let mut value = manifest();
        value.items[0]
            .metadata
            .insert("artist_id".into(), " Artist-42 ".into());
        value.items[1]
            .metadata
            .insert("artist_id".into(), "artist-42".into());
        assert!(value
            .validate()
            .unwrap_err()
            .contains("Artist appears in multiple dataset splits"));
    }

    #[test]
    fn permits_artist_tracks_within_one_split_and_missing_artist_ids() {
        let mut value = manifest();
        value.items[0]
            .metadata
            .insert("artist_id".into(), "artist-42".into());
        value.items[1]
            .metadata
            .insert("artist_id".into(), "   ".into());
        value.items[2].metadata.remove("artist_id");
        assert!(value.validate().is_ok());

        let mut same_artist_track = item("track-train-extra", DatasetSplit::Train, 'd');
        same_artist_track
            .metadata
            .insert("artist_id".into(), "ARTIST-42".into());
        value.items.push(same_artist_track);
        assert!(value.validate().is_ok());
    }

    #[test]
    fn assigns_artist_groups_deterministically_without_split_leakage() {
        let mut items = vec![
            item("a1", DatasetSplit::Train, 'a'),
            item("a2", DatasetSplit::Train, 'b'),
            item("b1", DatasetSplit::Train, 'c'),
            item("c1", DatasetSplit::Train, 'd'),
            item("d1", DatasetSplit::Train, 'e'),
        ];
        items[0]
            .metadata
            .insert("artist_id".into(), " Artist-A ".into());
        items[1]
            .metadata
            .insert("artist_id".into(), "artist-a".into());
        items[2]
            .metadata
            .insert("artist_id".into(), "artist-b".into());
        items[3]
            .metadata
            .insert("artist_id".into(), "artist-c".into());
        items[4]
            .metadata
            .insert("artist_id".into(), "artist-d".into());

        assign_splits(&mut items, "fixture-seed", 0.6, 0.2, 0.2).unwrap();
        assert_eq!(items[0].split, items[1].split);
        let mut repeated = items.clone();
        assign_splits(&mut repeated, "fixture-seed", 0.6, 0.2, 0.2).unwrap();
        assert_eq!(
            items.iter().map(|item| item.split).collect::<Vec<_>>(),
            repeated.iter().map(|item| item.split).collect::<Vec<_>>()
        );
        let present: HashSet<_> = items.iter().map(|item| item.split).collect();
        assert_eq!(present.len(), 3);
    }

    #[test]
    fn split_assignment_rejects_invalid_ratios_and_too_few_groups() {
        let mut value = manifest().items;
        assert!(assign_splits(&mut value, "seed", 0.7, 0.2, 0.2).is_err());
        value.truncate(2);
        assert!(assign_splits(&mut value, "seed", 0.7, 0.15, 0.15).is_err());
    }

    #[test]
    fn rejects_duplicate_ids_and_unsupported_manifest_versions() {
        let mut value = manifest();
        value.items[1].item_id = value.items[0].item_id.clone();
        assert!(value
            .validate()
            .unwrap_err()
            .contains("Duplicate dataset item ID"));
        let mut value = manifest();
        value.manifest_version += 1;
        assert!(value
            .validate()
            .unwrap_err()
            .contains("Unsupported dataset manifest"));
    }

    #[test]
    fn added_tracks_keep_stored_items_and_reject_reused_ids() {
        let item = |id: &str, digit: &str| {
            serde_json::json!({
                "item_id": id, "audio_sha256": digit.repeat(64), "duration_ms": 1000, "sample_rate": 48000,
                "channels": 2, "split": "train", "provenance": "test", "rights_basis": "test"
            })
        };
        let manifest = |items: Vec<serde_json::Value>| -> DatasetManifest {
            serde_json::from_value(serde_json::json!({"manifest_version": 1, "dataset_id": "d", "description": "d", "items": items})).unwrap()
        };
        let mut added = manifest(vec![item("two", "b")]);
        added
            .add_stored_items(manifest(vec![item("one", "a")]))
            .unwrap();
        assert_eq!(added.items.len(), 2);
        let mut clash = manifest(vec![item("one", "c")]);
        assert!(clash
            .add_stored_items(manifest(vec![item("one", "a")]))
            .is_err());
    }
}
