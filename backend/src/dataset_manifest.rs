//! Versioned, rights-aware dataset manifest contract for future neural training.
//!
//! This validates metadata only; it does not decode audio or verify ownership.
//! Rights declarations are user attestations and must be reviewed before training.
use serde::{Deserialize, Serialize};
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
    pub fn validate(&self) -> Result<(), String> {
        if self.manifest_version != DATASET_MANIFEST_VERSION {
            return Err(format!(
                "Unsupported dataset manifest version {} (supported: {}).",
                self.manifest_version, DATASET_MANIFEST_VERSION
            ));
        }
        if !valid_identifier(&self.dataset_id) {
            return Err("Dataset ID must be 1..128 ASCII letters, digits, '-' '_' or '.'."
                .into());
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
                return Err(format!("Item '{}' has an invalid SHA-256 digest.", item.item_id));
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
                    if let Some(previous_split) = artist_splits.insert(normalized_artist_id, item.split) {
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
                return Err(format!("Item '{}' duration must be in 1..3600000 ms.", item.item_id));
            }
            if !(8000..=192000).contains(&item.sample_rate) {
                return Err(format!("Item '{}' sample rate is outside 8000..192000 Hz.", item.item_id));
            }
            if !(1..=8).contains(&item.channels) {
                return Err(format!("Item '{}' channel count must be in 1..8.", item.item_id));
            }
            if item.provenance.trim().is_empty() {
                return Err(format!("Item '{}' is missing source provenance.", item.item_id));
            }
            if item.rights_basis.trim().is_empty() {
                return Err(format!("Item '{}' is missing its rights/license basis.", item.item_id));
            }
            splits.insert(item.split);
        }

        for required in [DatasetSplit::Train, DatasetSplit::Validation, DatasetSplit::Test] {
            if !splits.contains(&required) {
                return Err(format!("Dataset is missing the {:?} split.", required));
            }
        }
        Ok(())
    }
}

fn valid_identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value != "."
        && value != ".."
        && value.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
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
            dataset_id: "trip-hop-seed-v1".into(),
            description: "Rights-reviewed seed corpus".into(),
            items: vec![
                item("track-train", DatasetSplit::Train, 'a'),
                item("track-validation", DatasetSplit::Validation, 'b'),
                item("track-test", DatasetSplit::Test, 'c'),
            ],
        }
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
        assert!(value.validate().unwrap_err().contains("Test split"));
    }

    #[test]
    fn rejects_artist_leakage_across_splits_case_insensitively() {
        let mut value = manifest();
        value.items[0].metadata.insert("artist_id".into(), " Artist-42 ".into());
        value.items[1].metadata.insert("artist_id".into(), "artist-42".into());
        assert!(value.validate().unwrap_err().contains("Artist appears in multiple dataset splits"));
    }

    #[test]
    fn permits_artist_tracks_within_one_split_and_missing_artist_ids() {
        let mut value = manifest();
        value.items[0].metadata.insert("artist_id".into(), "artist-42".into());
        value.items[1].metadata.insert("artist_id".into(), "   ".into());
        value.items[2].metadata.remove("artist_id");
        assert!(value.validate().is_ok());

        let mut same_artist_track = item("track-train-extra", DatasetSplit::Train, 'd');
        same_artist_track.metadata.insert("artist_id".into(), "ARTIST-42".into());
        value.items.push(same_artist_track);
        assert!(value.validate().is_ok());
    }

    #[test]
    fn rejects_duplicate_ids_and_unsupported_manifest_versions() {
        let mut value = manifest();
        value.items[1].item_id = value.items[0].item_id.clone();
        assert!(value.validate().unwrap_err().contains("Duplicate dataset item ID"));
        let mut value = manifest();
        value.manifest_version += 1;
        assert!(value.validate().unwrap_err().contains("Unsupported dataset manifest"));
    }
}
