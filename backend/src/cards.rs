//! The server's graphics cards: what `hmmly-compute-cuda` detects, the ones a
//! request chose and who is using them. No card is chosen here.
use crate::http::api_error;
use axum::{http::StatusCode, response::Response};
use hmmly_compute::BackendCaps;
use serde::Serialize;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    OnceLock,
};

/// Card numbers fit the bits of the lease.
const MAX_CARDS: u32 = u64::BITS;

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
                .find(|card| card.card == number && card.usable && number < MAX_CARDS)
                .cloned()
                .ok_or_else(|| format!("This server has no usable card {number}."))
        })
        .collect()
}

pub(crate) fn invalid(message: String) -> Response {
    api_error(StatusCode::BAD_REQUEST, "INVALID_CARD", message)
}

/// One bit for each card that is in use.
static IN_USE: AtomicU64 = AtomicU64::new(0);

/// Held by whatever is using cards; each card has one holder at a time.
#[derive(Debug)]
pub(crate) struct Lease(u64);

impl Lease {
    /// All of `numbers` or none. `Err` names a card that is taken.
    pub(crate) fn acquire(numbers: &[u32]) -> Result<Self, u32> {
        let wanted = numbers.iter().try_fold(0u64, |mask, &number| {
            Ok::<u64, u32>(mask | 1u64.checked_shl(number).ok_or(number)?)
        })?;
        Self::take(wanted).map_err(u64::trailing_zeros)
    }

    /// Every card, so that nothing else runs.
    pub(crate) fn all() -> Option<Self> {
        Self::take(u64::MAX).ok()
    }

    /// `Err` holds the wanted cards that are taken.
    fn take(wanted: u64) -> Result<Self, u64> {
        IN_USE
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                (used & wanted == 0).then_some(used | wanted)
            })
            .map(|_| Self(wanted))
            .map_err(|used| used & wanted)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        IN_USE.fetch_and(!self.0, Ordering::AcqRel);
    }
}

pub(crate) fn any_in_use() -> bool {
    IN_USE.load(Ordering::Acquire) != 0
}

pub(crate) fn busy_response(card: u32) -> Response {
    api_error(
        StatusCode::CONFLICT,
        "GPU_BUSY",
        format!("Card {card} is busy with another job or check."),
    )
}

pub(crate) fn any_busy_response() -> Response {
    api_error(
        StatusCode::CONFLICT,
        "GPU_BUSY",
        "Wait until the running jobs and checks have finished.",
    )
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
        let first = Lease::acquire(&[0, 1]).unwrap();
        assert_eq!(Lease::acquire(&[2, 1]).unwrap_err(), 1);
        assert_eq!(Lease::acquire(&[64]).unwrap_err(), 64);
        assert!(Lease::all().is_none());
        // A refused request took nothing.
        let other = Lease::acquire(&[2]).unwrap();
        drop(first);
        assert!(any_in_use());
        drop(other);
        assert!(!any_in_use());
        assert!(Lease::all().is_some());
    }
}
