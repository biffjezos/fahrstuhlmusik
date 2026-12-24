//! The server's graphics cards: what `hmmly-compute-cuda` detects and the ones
//! a request chose. No card is chosen here. A [`Lease`] holds cards together
//! with what their user writes, so that no two users write the same files.
use crate::http::api_error;
use axum::{http::StatusCode, response::Response};
use hmmly_compute::BackendCaps;
use serde::Serialize;
use std::{
    collections::HashSet,
    path::PathBuf,
    sync::{LazyLock, Mutex, MutexGuard, OnceLock},
};

/// The cards do not change while the server runs.
pub(crate) fn detected() -> &'static BackendCaps {
    static CAPS: OnceLock<BackendCaps> = OnceLock::new();
    CAPS.get_or_init(hmmly_compute_cuda::detect)
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub(crate) struct Card {
    pub card: u32,
    pub name: String,
    pub memory_total_bytes: Option<u64>,
    /// The library offers formats to compute in on it.
    pub usable: bool,
}

pub(crate) fn listed(caps: &BackendCaps) -> Vec<Card> {
    caps.devices
        .iter()
        .map(|device| Card {
            card: device.info.ordinal,
            name: device.info.name.clone(),
            memory_total_bytes: device.info.total_memory_bytes,
            usable: !device.dtypes.is_empty(),
        })
        .collect()
}

/// The cards a request names, in its order: at least one, each once, listed and
/// usable.
pub(crate) fn chosen(caps: &BackendCaps, numbers: &[u32]) -> Result<Vec<Card>, String> {
    let cards = listed(caps);
    if numbers.is_empty() {
        return Err("Choose a graphics card.".to_owned());
    }
    numbers
        .iter()
        .enumerate()
        .map(|(index, &number)| {
            if numbers.iter().take(index).any(|&earlier| earlier == number) {
                return Err(format!("Card {number} is named twice."));
            }
            cards
                .iter()
                .find(|card| card.card == number && card.usable)
                .cloned()
                .ok_or_else(|| format!("This server has no usable card {number}."))
        })
        .collect()
}

pub(crate) fn invalid(message: String) -> Response {
    api_error(StatusCode::BAD_REQUEST, "INVALID_CARD", message)
}

/// What one holder at a time may use or write.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum Claim {
    Card(u32),
    /// Excludes every single card: the GPU check and deleting a model.
    EveryCard,
    /// A model's folder.
    Model(PathBuf),
    /// A training job's folder.
    Job(PathBuf),
    /// A dataset's tokens and source audio.
    Dataset(String),
    /// The one song that is being generated.
    Song,
}

impl Claim {
    fn clashes(&self, held: &HashSet<Self>) -> bool {
        let card = |claim: &Self| matches!(claim, Self::Card(_));
        held.contains(self)
            || (card(self) && held.contains(&Self::EveryCard))
            || (*self == Self::EveryCard && held.iter().any(card))
    }

    fn describe(&self) -> String {
        let name = |path: &PathBuf| {
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        };
        match self {
            Self::Card(number) => format!("Card {number} is busy with another job or check."),
            Self::EveryCard => "Wait until the running jobs and checks have finished.".to_owned(),
            Self::Model(path) => format!("The model '{}' is being written.", name(path)),
            Self::Job(path) => format!("The job '{}' is running.", name(path)),
            Self::Dataset(id) => format!("The dataset '{id}' is in use by another job."),
            Self::Song => "A song is already being generated.".to_owned(),
        }
    }
}

static HELD: LazyLock<Mutex<HashSet<Claim>>> = LazyLock::new(Mutex::default);

fn held() -> MutexGuard<'static, HashSet<Claim>> {
    HELD.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Held until dropped.
#[derive(Debug)]
pub(crate) struct Lease(Vec<Claim>);

impl Lease {
    /// All of `claims` or none, without waiting. `Err` names one that is taken.
    pub(crate) fn acquire(claims: impl IntoIterator<Item = Claim>) -> Result<Self, Claim> {
        let claims: Vec<Claim> = claims.into_iter().collect();
        let mut held = held();
        if let Some(taken) = claims.iter().find(|claim| claim.clashes(&held)) {
            return Err(taken.clone());
        }
        held.extend(claims.iter().cloned());
        Ok(Self(claims))
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut held = held();
        for claim in &self.0 {
            held.remove(claim);
        }
    }
}

pub(crate) fn any_card_in_use() -> bool {
    held()
        .iter()
        .any(|claim| matches!(claim, Claim::Card(_) | Claim::EveryCard))
}

pub(crate) fn busy_response(taken: Claim) -> Response {
    let code = match taken {
        Claim::Card(_) | Claim::EveryCard => "GPU_BUSY",
        _ => "BUSY",
    };
    api_error(StatusCode::CONFLICT, code, taken.describe())
}

/// The leases are one set per process, so tests that take them run one at a time.
#[cfg(test)]
pub(crate) static GPU_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use hmmly_compute::{ComputeBackend, DType, DeviceInfo, DeviceReport, Role};

    fn caps(usable: &[bool]) -> BackendCaps {
        let devices = usable
            .iter()
            .zip(0..)
            .map(|(&usable, ordinal)| DeviceReport {
                info: DeviceInfo {
                    backend: ComputeBackend::Cuda,
                    ordinal,
                    name: format!("card {ordinal}"),
                    total_memory_bytes: Some(8 << 30),
                },
                adapter: None,
                limits: None,
                features: Vec::new(),
                dtypes: if usable { vec![DType::F32] } else { Vec::new() },
                compute_class: None,
            })
            .collect();
        BackendCaps {
            backend: ComputeBackend::Cuda,
            train: Role::supported(vec![DType::F32]),
            infer: Role::supported(vec![DType::F32]),
            devices,
            compute_class: None,
        }
    }

    #[test]
    fn only_listed_usable_cards_can_be_chosen_once_each() {
        let caps = caps(&[true, false, true]);
        let numbers: Vec<u32> = chosen(&caps, &[2, 0])
            .unwrap()
            .iter()
            .map(|card| card.card)
            .collect();
        assert_eq!(numbers, [2, 0]);
        for refused in [&[][..], &[1], &[3], &[0, 0], &[u32::MAX]] {
            assert!(chosen(&caps, refused).is_err(), "{refused:?}");
        }
    }

    #[test]
    fn a_card_has_one_holder_and_others_stay_free() {
        let _serial = GPU_TESTS.lock().unwrap();
        let first = Lease::acquire([Claim::Card(0), Claim::Card(1)]).unwrap();
        let refused = Lease::acquire([Claim::Card(2), Claim::Card(1)]).unwrap_err();
        assert_eq!(refused, Claim::Card(1));
        assert!(Lease::acquire([Claim::EveryCard]).is_err());
        // A refused request took nothing.
        let other = Lease::acquire([Claim::Card(2)]).unwrap();
        drop(first);
        assert!(any_card_in_use());
        drop(other);
        assert!(!any_card_in_use());
        let all = Lease::acquire([Claim::EveryCard]).unwrap();
        assert!(Lease::acquire([Claim::Card(3)]).is_err());
        drop(all);
    }

    #[test]
    fn what_is_written_has_one_holder_even_on_two_free_cards() {
        let _serial = GPU_TESTS.lock().unwrap();
        let claims = |card| {
            [
                Claim::Card(card),
                Claim::Model("/data/models/one".into()),
                Claim::Job("/data/training-jobs/one".into()),
                Claim::Dataset("one".to_owned()),
                Claim::Song,
            ]
        };
        let [_, model, job, dataset, song] = claims(0);
        let first = Lease::acquire(claims(0)).unwrap();
        for shared in [model, job, dataset, song] {
            let refused = Lease::acquire([Claim::Card(1), shared.clone()]).unwrap_err();
            assert_eq!(refused, shared);
        }
        // Card 1 stayed free.
        drop(Lease::acquire([Claim::Card(1)]).unwrap());
        drop(first);
        drop(Lease::acquire(claims(1)).unwrap());
    }
}
