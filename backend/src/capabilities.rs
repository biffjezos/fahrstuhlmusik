//! What this machine can run: its cards, their memory and load, and whether a
//! model fits.
use crate::compute::{self, Backend, Card, Offer};
use anyhow::{anyhow, Result};
use hmmly_ml_audio::{config::GeneratorConfig, memory};
use serde::Serialize;
use std::process::Command;

/// Share of total GPU memory a job may be planned to use.
const USABLE_PERCENT: u64 = 92;

#[derive(Debug, Serialize)]
pub struct ReportedCard {
    #[serde(flatten)]
    card: Card,
    usable_memory_bytes: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct ReportedBackend {
    backend: Backend,
    name: &'static str,
    /// Why it cannot be used.
    reason: Option<String>,
    cards: Vec<ReportedCard>,
}

#[derive(Debug, Serialize)]
pub struct Capabilities {
    pub backends: Vec<ReportedBackend>,
    pub note: &'static str,
}

/// What a card is doing now. A value the driver does not report is left out.
#[derive(Debug, Serialize, PartialEq)]
pub struct GpuLoad {
    pub card: u32,
    pub utilization_percent: Option<f64>,
    pub memory_used_bytes: Option<u64>,
    pub memory_total_bytes: Option<u64>,
    pub temperature_celsius: Option<f64>,
    pub power_watts: Option<f64>,
}

fn parse_load(line: &str) -> Option<GpuLoad> {
    let mut fields = line.split(',').map(str::trim);
    let card = fields.next()?.parse().ok()?;
    let mut next = || fields.next().and_then(|field| field.parse::<f64>().ok());
    let mebibytes = |value: Option<f64>| value.map(|v| (v as u64) << 20);
    Some(GpuLoad {
        card,
        utilization_percent: next(),
        memory_used_bytes: mebibytes(next()),
        memory_total_bytes: mebibytes(next()),
        temperature_celsius: next(),
        power_watts: next(),
    })
}

/// The load of every card. The server image numbers them as the driver's
/// monitor does (`CUDA_DEVICE_ORDER`).
pub fn gpu_load() -> Option<Vec<GpuLoad>> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter_map(parse_load)
            .collect(),
    )
}

fn usable(total_bytes: u64) -> u64 {
    total_bytes / 100 * USABLE_PERCENT
}

#[derive(Debug, Clone, Copy)]
pub enum Work {
    Train,
    Generate,
}

/// Refuse a model that cannot fit on `card`, which holds all of it. A card of
/// unknown size is not refused; the workers still fail cleanly when memory runs
/// out.
pub(crate) fn check_fits(card: &Card, config: &GeneratorConfig, work: Work) -> Result<()> {
    let Some(total) = card.memory_total_bytes else {
        return Ok(());
    };
    let (needed, verb) = match work {
        Work::Train => (memory::training_bytes(config)?, "trained"),
        Work::Generate => (memory::generation_bytes(config)?, "used for generation"),
    };
    if needed > usable(total) {
        return Err(anyhow!(
            "This model cannot be {verb} on card {} ({}): it needs about {:.1} GB of GPU memory and {:.1} GB is usable. Choose a smaller model.",
            card.card, card.name, needed as f64 / 1e9, usable(total) as f64 / 1e9
        ));
    }
    Ok(())
}

/// Refuse a model that fits on no usable card of `cards`.
pub(crate) fn check_fits_any(cards: &[Card], config: &GeneratorConfig, work: Work) -> Result<()> {
    let mut refusal = Ok(());
    for card in cards.iter().filter(|card| card.usable) {
        refusal = check_fits(card, config, work);
        if refusal.is_ok() {
            break;
        }
    }
    refusal
}

fn reported(offer: &Offer) -> ReportedBackend {
    ReportedBackend {
        backend: offer.backend,
        name: offer.name,
        reason: offer.reason.clone(),
        cards: offer
            .cards
            .iter()
            .map(|card| ReportedCard {
                usable_memory_bytes: card.memory_total_bytes.map(usable),
                card: card.clone(),
            })
            .collect(),
    }
}

pub fn report() -> Capabilities {
    Capabilities {
        backends: compute::offers().iter().map(reported).collect(),
        note: "Memory figures are estimates and have not been measured on this hardware.",
    }
}

/// The dimensions the tests work with.
#[cfg(test)]
pub(crate) fn example_config() -> GeneratorConfig {
    use hmmly_ml_audio::config::{Precision, Shape};
    GeneratorConfig::new(
        Shape {
            layers: 12,
            hidden_size: 768,
            attention_heads: 12,
            feed_forward_size: 3_072,
            context_frames: 4_500,
            chunk_frames: 300,
            memory_tokens: 256,
        },
        Precision::Float32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_load_and_leaves_out_what_is_not_reported() {
        let load = parse_load("1, 98, 6100, 8192, 71, [N/A]").unwrap();
        assert_eq!(load.card, 1);
        assert_eq!(load.utilization_percent, Some(98.0));
        assert_eq!(load.memory_used_bytes, Some(6100 << 20));
        assert_eq!(load.memory_total_bytes, Some(8192 << 20));
        assert_eq!(load.temperature_celsius, Some(71.0));
        assert_eq!(load.power_watts, None);
    }

    fn card(gigabytes: u64) -> Card {
        Card {
            card: 0,
            name: "test".to_owned(),
            memory_total_bytes: Some(gigabytes << 30),
            usable: true,
        }
    }

    #[test]
    fn plans_by_gpu_memory() {
        let large = example_config();
        assert!(check_fits(&card(8), &large, Work::Train).is_ok());
        assert!(check_fits(&card(4), &large, Work::Train).is_err());
        assert!(check_fits_any(&[card(4), card(8)], &large, Work::Train).is_ok());
        assert!(check_fits_any(&[card(4)], &large, Work::Train).is_err());
        let small = GeneratorConfig {
            layers: 4,
            hidden_size: 256,
            attention_heads: 4,
            feed_forward_size: 1_024,
            context_frames: 900,
            memory_tokens: 32,
            ..large.clone()
        };
        assert!(check_fits(&card(4), &small, Work::Train).is_ok());
        assert!(check_fits_any(&[], &large, Work::Train).is_ok());
    }
}
