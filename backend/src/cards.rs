//! The server's graphics cards: what `hmmly-compute-cuda` detects and the ones
//! a request chose. No card is chosen here.
use crate::http::api_error;
use axum::{http::StatusCode, response::Response};
use hmmly_compute::BackendCaps;
use serde::Serialize;
use std::sync::OnceLock;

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
}
