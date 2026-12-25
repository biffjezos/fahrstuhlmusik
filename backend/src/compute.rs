//! What the server computes on: its backends and their cards, the choice a
//! request makes among them, and the engines that live in `hmmly-ml` for each.
//! Nothing is chosen here, and no backend stands in for another.
use crate::http::api_error;
use anyhow::{Context, Result};
use axum::{http::StatusCode, response::Response};
use hmmly_audio::Planar;
use hmmly_compute::{BackendCaps, ComputeBackend, Role};
use hmmly_compute_cuda::CudaRuntime;
use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_audio::{
    codec::{EncodecDecoder, EncodecEncoder},
    model::Frame,
    spectral::{self, Engine as _, Frames, Model},
};
use hmmly_ml_audio_cuda::{CudaEncodecDecoder, CudaEncodecEncoder, Matmul};
use hmmly_ml_audio_wgpu::{WgpuEncodecDecoder, WgpuEncodecEncoder};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    sync::{atomic::AtomicBool, Arc, Mutex, OnceLock},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Backend {
    Cpu,
    Cuda,
    Vulkan,
}

impl Backend {
    fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Cuda => "CUDA",
            Self::Vulkan => "Vulkan",
        }
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub(crate) struct Card {
    pub card: u32,
    pub name: String,
    pub memory_total_bytes: Option<u64>,
    /// The library offers formats to compute in on it.
    pub usable: bool,
}

/// One backend of this machine: its cards, or why it cannot be used.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub(crate) struct Offer {
    pub backend: Backend,
    pub name: &'static str,
    pub reason: Option<String>,
    pub cards: Vec<Card>,
}

/// What a library's report says about `backend`.
fn offer(backend: Backend, caps: &BackendCaps) -> Offer {
    debug_assert_ne!(caps.backend, ComputeBackend::Cpu);
    let reason = match &caps.train {
        Role::Unsupported { reason } => Some(reason.text.clone()),
        Role::Supported { .. } => None,
    };
    Offer {
        backend,
        name: backend.label(),
        reason,
        cards: caps
            .devices
            .iter()
            .map(|device| Card {
                card: device.info.ordinal,
                name: device.info.name.clone(),
                memory_total_bytes: device.info.total_memory_bytes,
                usable: !device.dtypes.is_empty(),
            })
            .collect(),
    }
}

/// The CPU is offered only where the operator has said so.
fn cpu(enabled: bool) -> Offer {
    let cards = if enabled {
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        vec![Card {
            card: 0,
            name: format!("{threads} threads"),
            memory_total_bytes: None,
            usable: true,
        }]
    } else {
        Vec::new()
    };
    Offer {
        backend: Backend::Cpu,
        name: Backend::Cpu.label(),
        reason: (!enabled).then(|| "Not switched on: the server sets ENABLE_CPU=1.".to_owned()),
        cards,
    }
}

/// Every backend of this machine. It does not change while the server runs.
pub(crate) fn offers() -> &'static [Offer] {
    static OFFERS: OnceLock<Vec<Offer>> = OnceLock::new();
    OFFERS.get_or_init(|| {
        vec![
            offer(Backend::Cuda, &hmmly_compute_cuda::detect()),
            offer(
                Backend::Vulkan,
                &pollster::block_on(hmmly_compute_wgpu::detect()),
            ),
            cpu(std::env::var("ENABLE_CPU").is_ok_and(|value| value == "1")),
        ]
    })
}

/// The cards a request names on `backend`, in its order: at least one, each
/// once, listed and usable. Only CUDA puts a step on several.
pub(crate) fn chosen(
    offers: &[Offer],
    backend: Backend,
    numbers: &[u32],
) -> Result<Vec<Card>, String> {
    let name = backend.label();
    let offer = offers
        .iter()
        .find(|offer| offer.backend == backend)
        .ok_or_else(|| format!("This server has no {name}."))?;
    if numbers.is_empty() {
        return Err("Choose a graphics card.".to_owned());
    }
    if numbers.len() > 1 && backend != Backend::Cuda {
        return Err(format!("{name} computes on one card."));
    }
    numbers
        .iter()
        .enumerate()
        .map(|(index, &number)| {
            if numbers.iter().take(index).any(|&earlier| earlier == number) {
                return Err(format!("Card {number} is named twice."));
            }
            offer
                .cards
                .iter()
                .find(|card| card.card == number && card.usable)
                .cloned()
                .ok_or_else(|| format!("This server has no usable {name} card {number}."))
        })
        .collect()
}

pub(crate) fn invalid(message: String) -> Response {
    api_error(StatusCode::BAD_REQUEST, "INVALID_CARD", message)
}

/// An opened card.
pub(crate) enum Device {
    Cpu,
    Cuda {
        runtime: CudaRuntime,
        matmul: Matmul,
    },
    Vulkan(Box<WgpuDevice>),
}

impl Device {
    pub(crate) fn open(backend: Backend, card: u32) -> Result<Self> {
        let unusable = || format!("Cannot use {} card {card}.", backend.label());
        Ok(match backend {
            Backend::Cpu => Self::Cpu,
            Backend::Cuda => {
                let runtime = CudaRuntime::new(card).with_context(unusable)?;
                let matmul = Matmul::best(std::slice::from_ref(&runtime))?;
                Self::Cuda { runtime, matmul }
            }
            Backend::Vulkan => Self::Vulkan(Box::new(
                pollster::block_on(WgpuDevice::request(card)).with_context(unusable)?,
            )),
        })
    }

    /// How CUDA computes matrix products; other backends have one way.
    pub(crate) fn matmul(&self) -> Option<&'static str> {
        match self {
            Self::Cuda { matmul, .. } => Some(matmul.name()),
            Self::Cpu | Self::Vulkan(_) => None,
        }
    }

    pub(crate) fn encoder<'a>(&'a self, host: &'a EncodecEncoder) -> Result<Encoder<'a>> {
        Ok(match self {
            Self::Cpu => Encoder::Cpu(host),
            Self::Cuda { runtime, matmul } => Encoder::Cuda(Box::new(
                CudaEncodecEncoder::with_matmul(runtime, host, *matmul)?,
            )),
            Self::Vulkan(device) => Encoder::Vulkan(Box::new(pollster::block_on(
                WgpuEncodecEncoder::new(device, host),
            )?)),
        })
    }

    pub(crate) fn decoder<'a>(&'a self, host: &'a EncodecDecoder) -> Result<Decoder<'a>> {
        Ok(match self {
            Self::Cpu => Decoder::Cpu(host),
            Self::Cuda { runtime, matmul } => Decoder::Cuda(Box::new(
                CudaEncodecDecoder::with_matmul(runtime, host, *matmul)?,
            )),
            Self::Vulkan(device) => Decoder::Vulkan(Box::new(pollster::block_on(
                WgpuEncodecDecoder::new(device, host),
            )?)),
        })
    }
}

pub(crate) enum Encoder<'a> {
    Cpu(&'a EncodecEncoder),
    Cuda(Box<CudaEncodecEncoder<'a>>),
    Vulkan(Box<WgpuEncodecEncoder<'a>>),
}

impl Encoder<'_> {
    pub(crate) fn encode_segment(&self, audio: &Planar) -> Result<Vec<Frame>> {
        Ok(match self {
            Self::Cpu(host) => host.encode_segment(audio)?,
            Self::Cuda(encoder) => pollster::block_on(encoder.encode_segment(audio))?,
            Self::Vulkan(encoder) => pollster::block_on(encoder.encode_segment(audio))?,
        })
    }
}

pub(crate) enum Decoder<'a> {
    Cpu(&'a EncodecDecoder),
    Cuda(Box<CudaEncodecDecoder<'a>>),
    Vulkan(Box<WgpuEncodecDecoder<'a>>),
}

impl Decoder<'_> {
    pub(crate) fn decode_segment(&self, frames: &[Frame]) -> Result<[Vec<f32>; 2]> {
        Ok(match self {
            Self::Cpu(host) => host.decode_segment(frames)?,
            Self::Cuda(decoder) => pollster::block_on(decoder.decode_segment(frames))?,
            Self::Vulkan(decoder) => pollster::block_on(decoder.decode_segment(frames))?,
        })
    }
}

/// The Spectral model's engine on one card.
pub(crate) enum Spectral {
    Cpu,
    Cuda(hmmly_ml_audio_cuda::SpectralEngine),
    Vulkan(hmmly_ml_audio_wgpu::SpectralEngine),
}

impl Spectral {
    pub(crate) fn train(&self, model: &mut Model, frames: &Frames) -> Result<()> {
        match self {
            Self::Cpu => spectral::cpu::train(model, frames)?,
            Self::Cuda(engine) => pollster::block_on(engine.train(model, frames))?,
            Self::Vulkan(engine) => pollster::block_on(engine.train(model, frames))?,
        }
        Ok(())
    }

    pub(crate) fn generate(
        &self,
        model: &Model,
        seconds: f32,
        temperature: f32,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        Ok(match self {
            Self::Cpu => spectral::cpu::generate(model, seconds, temperature, cancel)?,
            Self::Cuda(engine) => {
                pollster::block_on(engine.generate(model, seconds, temperature, cancel))?
            }
            Self::Vulkan(engine) => {
                pollster::block_on(engine.generate(model, seconds, temperature, cancel))?
            }
        })
    }
}

/// One Spectral engine for each card a request has chosen, built on first use.
#[derive(Default)]
pub(crate) struct SpectralEngines(Mutex<HashMap<(Backend, u32), Arc<Spectral>>>);

impl SpectralEngines {
    pub(crate) fn on(&self, backend: Backend, card: u32) -> Result<Arc<Spectral>> {
        let mut engines = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(engine) = engines.get(&(backend, card)) {
            return Ok(engine.clone());
        }
        let engine = Arc::new(match Device::open(backend, card)? {
            Device::Cpu => Spectral::Cpu,
            Device::Cuda { runtime, .. } => {
                Spectral::Cuda(hmmly_ml_audio_cuda::SpectralEngine::new(&runtime)?)
            }
            Device::Vulkan(device) => Spectral::Vulkan(pollster::block_on(
                hmmly_ml_audio_wgpu::SpectralEngine::new(&device),
            )?),
        });
        engines.insert((backend, card), engine.clone());
        Ok(engine)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offers_of(backend: Backend, usable: &[bool]) -> Vec<Offer> {
        vec![Offer {
            backend,
            name: backend.label(),
            reason: None,
            cards: usable
                .iter()
                .zip(0..)
                .map(|(&usable, card)| Card {
                    card,
                    name: format!("card {card}"),
                    memory_total_bytes: Some(8 << 30),
                    usable,
                })
                .collect(),
        }]
    }

    #[test]
    fn only_listed_usable_cards_can_be_chosen_once_each() {
        let offers = offers_of(Backend::Cuda, &[true, false, true]);
        let numbers: Vec<u32> = chosen(&offers, Backend::Cuda, &[2, 0])
            .unwrap()
            .iter()
            .map(|card| card.card)
            .collect();
        assert_eq!(numbers, [2, 0]);
        for refused in [&[][..], &[1], &[3], &[0, 0], &[u32::MAX]] {
            assert!(
                chosen(&offers, Backend::Cuda, refused).is_err(),
                "{refused:?}"
            );
        }
        // No other backend stands in.
        assert!(chosen(&offers, Backend::Vulkan, &[0]).is_err());
        assert!(chosen(&offers, Backend::Cpu, &[0]).is_err());
    }

    #[test]
    fn only_cuda_takes_several_cards() {
        let offers = offers_of(Backend::Vulkan, &[true, true]);
        assert!(chosen(&offers, Backend::Vulkan, &[0]).is_ok());
        assert!(chosen(&offers, Backend::Vulkan, &[0, 1]).is_err());
    }

    #[test]
    fn the_cpu_is_offered_only_when_switched_on() {
        let off = cpu(false);
        assert!(off.cards.is_empty() && off.reason.is_some());
        assert!(chosen(&[off], Backend::Cpu, &[0]).is_err());
        assert!(chosen(&[cpu(true)], Backend::Cpu, &[0]).is_ok());
    }
}
