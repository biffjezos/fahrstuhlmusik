//! Who is using what. A [`Lease`] holds cards together with what their user
//! writes, so that no two users write the same files.
use crate::{compute::Backend, http::api_error};
use axum::{http::StatusCode, response::Response};
use std::{
    collections::HashSet,
    path::PathBuf,
    sync::{LazyLock, Mutex, MutexGuard},
};

/// What one holder at a time may use or write.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum Claim {
    /// A CUDA card.
    Card(u32),
    /// Vulkan's card, which may be any of the CUDA ones.
    Wgpu,
    Cpu,
    /// Excludes all of the above: the GPU check and deleting a model.
    EveryCard,
    /// A model's folder.
    Model(String),
    /// A training job's folder.
    Job(PathBuf),
    /// A dataset's tokens and source audio.
    Dataset(String),
    /// Generation on a device. Training on it may hold its claim meanwhile,
    /// and pauses until this one is dropped.
    Generates(Box<Claim>),
    /// The one song that is being generated.
    Song,
    /// An upload session's folder.
    Upload(PathBuf),
}

impl Claim {
    /// The claim that using `card` of `backend` takes.
    pub(crate) fn on(backend: Backend, card: u32) -> Self {
        match backend {
            Backend::Cuda => Self::Card(card),
            Backend::Wgpu => Self::Wgpu,
            Backend::Cpu => Self::Cpu,
        }
    }

    /// Generating with `card` of `backend`.
    pub(crate) fn generating(backend: Backend, card: u32) -> Self {
        Self::Generates(Box::new(Self::on(backend, card)))
    }

    fn computes(&self) -> bool {
        matches!(
            self,
            Self::Card(_) | Self::Wgpu | Self::Cpu | Self::Generates(_)
        )
    }

    /// Whether two computing claims may mean the same hardware.
    fn same_device(&self, other: &Self) -> bool {
        self == other
            || matches!(
                (self, other),
                (Self::Card(_), Self::Wgpu) | (Self::Wgpu, Self::Card(_))
            )
    }

    /// Whether a held claim generates on the device of `self`.
    fn generation_in(&self, held: &HashSet<Self>) -> bool {
        held.iter()
            .any(|claim| matches!(claim, Self::Generates(on) if self.same_device(on)))
    }

    fn clashes(&self, held: &HashSet<Self>) -> bool {
        // Generating does not clash with a device that is computing already:
        // that work pauses. The other way round it does.
        let taken = match self {
            Self::Generates(on) => on.generation_in(held),
            _ => {
                held.iter()
                    .any(|claim| !matches!(claim, Self::Generates(_)) && self.same_device(claim))
                    || self.generation_in(held)
            }
        };
        taken
            || (self.computes() && held.contains(&Self::EveryCard))
            || (*self == Self::EveryCard && held.iter().any(Self::computes))
    }

    pub(crate) fn describe(&self) -> String {
        let name = |path: &PathBuf| {
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        };
        match self {
            Self::Card(number) => format!("Card {number} is busy with another job or check."),
            Self::Wgpu => "The Vulkan card is busy with another job or check.".to_owned(),
            Self::Cpu => "The CPU is busy with another job.".to_owned(),
            Self::EveryCard => "Wait until the running jobs and checks have finished.".to_owned(),
            Self::Model(model) => format!("The model '{model}' is being written."),
            Self::Job(path) => format!("The job '{}' is running.", name(path)),
            Self::Dataset(id) => format!("The dataset '{id}' is in use by another job."),
            Self::Generates(_) => "Audio is being generated on that device.".to_owned(),
            Self::Song => "A song is already being generated.".to_owned(),
            Self::Upload(_) => "The upload session is busy.".to_owned(),
        }
    }
}

/// Whether two jobs, each on the cards of its backend, may meet on one device:
/// one of them then waits for or pauses the other.
pub(crate) fn share_device(one: (Backend, &[u32]), other: (Backend, &[u32])) -> bool {
    one.1.iter().any(|&card| {
        let claim = Claim::on(one.0, card);
        other
            .1
            .iter()
            .any(|&card| claim.same_device(&Claim::on(other.0, card)))
    })
}

/// Whether audio is being generated on the device of `claim`.
pub(crate) fn generating_on(claim: &Claim) -> bool {
    claim.generation_in(&held())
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
        .any(|claim| claim.computes() || *claim == Claim::EveryCard)
}

pub(crate) fn busy_response(taken: Claim) -> Response {
    let code = match taken {
        Claim::Card(_) | Claim::Wgpu | Claim::EveryCard | Claim::Generates(_) => "GPU_BUSY",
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

    #[test]
    fn jobs_meet_on_the_same_card_and_on_vulkan_with_any_cuda_card() {
        let (cuda, wgpu, cpu) = (Backend::Cuda, Backend::Wgpu, Backend::Cpu);
        assert!(share_device((cuda, &[0, 1]), (cuda, &[1])));
        assert!(!share_device((cuda, &[0]), (cuda, &[1])));
        assert!(share_device((wgpu, &[0]), (cuda, &[3])));
        assert!(share_device((cpu, &[0]), (cpu, &[0])));
        assert!(!share_device((cpu, &[0]), (cuda, &[0])));
    }

    #[test]
    fn generating_pauses_a_card_in_use_and_holds_off_new_work() {
        let _serial = GPU_TESTS.lock().unwrap();
        let training = Lease::acquire([Claim::on(Backend::Cuda, 7)]).unwrap();
        let song = Lease::acquire([Claim::generating(Backend::Cuda, 7)]).unwrap();
        assert!(generating_on(&Claim::on(Backend::Cuda, 7)));
        assert!(!generating_on(&Claim::on(Backend::Cuda, 8)));
        assert!(Lease::acquire([Claim::generating(Backend::Cuda, 7)]).is_err());
        drop(training);
        assert!(Lease::acquire([Claim::on(Backend::Cuda, 7)]).is_err());
        drop(song);
        assert!(!generating_on(&Claim::on(Backend::Cuda, 7)));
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
    fn vulkan_may_be_any_cuda_card_and_the_cpu_is_apart() {
        let _serial = GPU_TESTS.lock().unwrap();
        let card = Lease::acquire([Claim::on(Backend::Cuda, 1)]).unwrap();
        assert!(Lease::acquire([Claim::on(Backend::Wgpu, 0)]).is_err());
        let cpu = Lease::acquire([Claim::on(Backend::Cpu, 0)]).unwrap();
        assert!(Lease::acquire([Claim::Cpu]).is_err());
        drop(card);
        let vulkan = Lease::acquire([Claim::Wgpu]).unwrap();
        assert!(Lease::acquire([Claim::Card(0)]).is_err());
        drop(vulkan);
        assert!(Lease::acquire([Claim::EveryCard]).is_err());
        drop(cpu);
        drop(Lease::acquire([Claim::EveryCard]).unwrap());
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
