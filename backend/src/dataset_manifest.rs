//! Versioned, rights-aware dataset manifest contract for future neural training.
//!
//! This validates metadata only; it does not decode audio or verify ownership.
//! Rights declarations are user attestations and must be reviewed before training.
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use sha2::{Digest, Sha256};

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


/// Assign deterministic, leakage-resistant splits while keeping each artist group intact.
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
    if ratios.iter().any(|ratio| !ratio.is_finite() || *ratio <= 0.0)
        || (ratios.iter().sum::<f64>() - 1.0).abs() > 1e-6
    {
        return Err("Split ratios must be positive finite values summing to 1.".into());
    }

    let mut groups = HashMap::<String, Vec<usize>>::new();
    for (index, item) in items.iter().enumerate() {
        let key = item.metadata.get("artist_id")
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

    let targets = [
        items.len() as f64 * train_ratio,
        items.len() as f64 * validation_ratio,
        items.len() as f64 * test_ratio,
    ];
    let splits = [DatasetSplit::Train, DatasetSplit::Validation, DatasetSplit::Test];
    let mut counts = [0usize; 3];
    let mut assignments = vec![DatasetSplit::Train; items.len()];

    for (group_index, (_, indices)) in ordered.iter().enumerate() {
        let selected = if group_index < 3 {
            group_index
        } else {
            (0..3).max_by(|a, b| {
                let deficit_a = targets[*a] - counts[*a] as f64;
                let deficit_b = targets[*b] - counts[*b] as f64;
                deficit_a.total_cmp(&deficit_b).then_with(|| b.cmp(a))
            }).unwrap()
        };
        for index in indices {
            assignments[*index] = splits[selected];
        }
        counts[selected] += indices.len();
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
    fn assigns_artist_groups_deterministically_without_split_leakage() {
        let mut items = vec![
            item("a1", DatasetSplit::Train, 'a'),
            item("a2", DatasetSplit::Train, 'b'),
            item("b1", DatasetSplit::Train, 'c'),
            item("c1", DatasetSplit::Train, 'd'),
            item("d1", DatasetSplit::Train, 'e'),
        ];
        items[0].metadata.insert("artist_id".into(), " Artist-A ".into());
        items[1].metadata.insert("artist_id".into(), "artist-a".into());
        items[2].metadata.insert("artist_id".into(), "artist-b".into());
        items[3].metadata.insert("artist_id".into(), "artist-c".into());
        items[4].metadata.insert("artist_id".into(), "artist-d".into());

        assign_splits(&mut items, "fixture-seed", 0.6, 0.2, 0.2).unwrap();
        assert_eq!(items[0].split, items[1].split);
        let mut repeated = items.clone();
        assign_splits(&mut repeated, "fixture-seed", 0.6, 0.2, 0.2).unwrap();
        assert_eq!(items.iter().map(|item| item.split).collect::<Vec<_>>(),
                   repeated.iter().map(|item| item.split).collect::<Vec<_>>());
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
        assert!(value.validate().unwrap_err().contains("Duplicate dataset item ID"));
        let mut value = manifest();
        value.manifest_version += 1;
        assert!(value.validate().unwrap_err().contains("Unsupported dataset manifest"));
    }
}


/// Assign deterministic group-aware splits before manifest validation.
///
/// Items with the same non-empty `metadata.artist_id` are assigned together;
/// items without an artist ID are grouped by their source audio digest.
/// The thresholds are integer basis points (10,000 = 100%). This helper does
/// not establish artist identity or rights; callers must supply trustworthy
/// metadata and review the resulting split counts.
pub fn assign_grouped_splits(
    items: &mut [DatasetItem],
    seed: &str,
    train_basis_points: u16,
    validation_basis_points: u16,
) -> Result<(), String> {
    if seed.trim().is_empty() {
        return Err("Split assignment seed must not be empty.".into());
    }
    if train_basis_points == 0
        || validation_basis_points == 0
        || u32::from(train_basis_points) + u32::from(validation_basis_points) >= 10_000
    {
        return Err("Train and validation proportions must be non-zero and sum to less than 10000 basis points.".into());
    }

    let train_end = u32::from(train_basis_points);
    let validation_end = train_end + u32::from(validation_basis_points);
    let mut group_splits = HashMap::<String, DatasetSplit>::new();

    for item in items {
        let group = match item.metadata.get("artist_id") {
            Some(value) if !value.trim().is_empty() => {
                format!("artist:{}", value.trim().to_lowercase())
            }
            _ => format!("audio:{}", item.audio_sha256.to_ascii_lowercase()),
        };
        let split = *group_splits.entry(group.clone()).or_insert_with(|| {
            use sha2::{Digest, Sha256};
            let mut hasher = Sha256::new();
            hasher.update(seed.as_bytes());
            hasher.update([0]);
            hasher.update(group.as_bytes());
            let digest = hasher.finalize();
            let bucket = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]) % 10_000;
            if bucket < train_end {
                DatasetSplit::Train
            } else if bucket < validation_end {
                DatasetSplit::Validation
            } else {
                DatasetSplit::Test
            }
        });
        item.split = split;
    }
    Ok(())
}

#[cfg(test)]
mod split_assignment_tests {
    use super::*;

    fn item(id: &str, digest: char, artist: Option<&str>) -> DatasetItem {
        let mut metadata = HashMap::new();
        if let Some(artist) = artist {
            metadata.insert("artist_id".into(), artist.into());
        }
        DatasetItem {
            item_id: id.into(),
            audio_sha256: digest.to_string().repeat(64),
            duration_ms: 180_000,
            sample_rate: 44_100,
            channels: 2,
            split: DatasetSplit::Train,
            provenance: "Reviewed source record".into(),
            rights_basis: "Documented permission".into(),
            metadata,
        }
    }

    #[test]
    fn assignment_is_deterministic_and_keeps_artist_groups_together() {
        let mut first = vec![
            item("a-1", 'a', Some("Artist A")),
            item("a-2", 'b', Some(" artist a ")),
            item("b-1", 'c', Some("Artist B")),
            item("solo", 'd', None),
        ];
        let mut second = first.clone();
        assign_grouped_splits(&mut first, "corpus-v1", 8000, 1000).unwrap();
        assign_grouped_splits(&mut second, "corpus-v1", 8000, 1000).unwrap();
        assert_eq!(first, second);
        assert_eq!(first[0].split, first[1].split);
    }

    #[test]
    fn assignment_rejects_invalid_proportions_and_empty_seed() {
        let mut items = vec![item("one", 'a', None)];
        assert!(assign_grouped_splits(&mut items, " ", 8000, 1000).is_err());
        assert!(assign_grouped_splits(&mut items, "seed", 0, 1000).is_err());
        assert!(assign_grouped_splits(&mut items, "seed", 8000, 2000).is_err());
    }
}
