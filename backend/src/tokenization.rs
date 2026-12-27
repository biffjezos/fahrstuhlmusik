//! The server's processing queue: a recording is made into what a trainer
//! reads, tokens or frames, so that training only trains. Recordings are
//! processed side by side: on the processor one for each core, on a graphics
//! card one at a time, each card beside the others.
use crate::{
    claims::{self, Claim, Lease},
    codec_runtime,
    compute::{Backend, Device},
    dataset_ingest, frames,
};
use anyhow::Result;
use hmmly_ml_audio::codec::EncodecEncoder;
use serde::Serialize;
use std::{
    collections::{HashMap, HashSet, VecDeque},
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard, PoisonError, Weak},
    thread,
    time::Duration,
};
use tokio::sync::RwLock;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub(crate) enum State {
    /// Behind other recordings, or waiting for the device.
    Queued {
        waiting: Option<String>,
    },
    /// `segments` of just under a second are done.
    Running {
        segments: usize,
    },
    Done,
    Failed {
        error: String,
    },
    /// Not asked for, or stopped.
    None,
}

/// What is made of a recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Product {
    /// The Transformer's tokens, made on this device.
    Tokens { backend: Backend, card: u32 },
    /// The Spectral model's frames of this window.
    Frames { fft_size: u32 },
}

impl Product {
    /// What a recording's state is kept under.
    fn key(self, digest: &str) -> String {
        match self {
            Self::Tokens { .. } => digest.to_owned(),
            Self::Frames { fft_size } => format!("{digest}/{fft_size}"),
        }
    }
}

/// What work runs on: the processor's cores, or one graphics card.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Lane {
    Processor,
    Card(Claim),
}

impl Lane {
    /// How many recordings it works on at once.
    fn width(&self) -> usize {
        match self {
            Self::Processor => {
                thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
            }
            Self::Card(_) => 1,
        }
    }
}

impl Product {
    fn lane(self) -> Lane {
        match self {
            Self::Tokens { backend, card } if backend != Backend::Cpu => {
                Lane::Card(Claim::on(backend, card))
            }
            _ => Lane::Processor,
        }
    }
}

#[derive(Default)]
struct Inner {
    states: HashMap<String, State>,
    order: VecDeque<(String, Product)>,
    workers: HashMap<Lane, usize>,
    /// Being worked on, so that no second worker takes the same.
    running: HashSet<String>,
}

pub(crate) struct Queue {
    inner: Mutex<Inner>,
    root: PathBuf,
    dataset_lock: Arc<RwLock<()>>,
    /// Read once for all recordings.
    weights: Mutex<Option<Arc<EncodecEncoder>>>,
    /// The processor is claimed once for all of its workers.
    processor: Mutex<Weak<Lease>>,
}

impl Queue {
    pub(crate) fn new(root: PathBuf, dataset_lock: Arc<RwLock<()>>) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::default(),
            root,
            dataset_lock,
            weights: Mutex::default(),
            processor: Mutex::default(),
        })
    }

    fn inner(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn made(&self, digest: &str, product: Product) -> bool {
        match product {
            Product::Tokens { .. } => codec_runtime::has_audio_tokens(&self.root, digest),
            Product::Frames { fft_size } => {
                frames::audio_path(&self.root, fft_size, digest).is_file()
            }
        }
    }

    pub(crate) fn state(&self, digest: &str, product: Product) -> State {
        if let Some(state) = self.inner().states.get(&product.key(digest)) {
            if *state != State::Done {
                return state.clone();
            }
        }
        if self.made(digest, product) {
            State::Done
        } else {
            State::None
        }
    }

    /// Queue a recording the server holds, unless it is done or queued.
    pub(crate) fn add(self: &Arc<Self>, digest: &str, product: Product) -> State {
        if self.made(digest, product) {
            return State::Done;
        }
        let key = product.key(digest);
        let mut inner = self.inner();
        if let Some(state @ (State::Queued { .. } | State::Running { .. })) = inner.states.get(&key)
        {
            return state.clone();
        }
        let queued = State::Queued { waiting: None };
        inner.states.insert(key, queued.clone());
        inner.order.push_back((digest.to_owned(), product));
        let lane = product.lane();
        let workers = inner.workers.entry(lane.clone()).or_default();
        if *workers < lane.width() {
            *workers += 1;
            let queue = Arc::clone(self);
            thread::spawn(move || queue.work(&lane));
        }
        queued
    }

    /// Leave a recording out, or stop working on it, for one product or all.
    pub(crate) fn cancel(&self, digest: &str, product: Option<Product>) {
        let wanted = |queued: &str| match product {
            Some(product) => queued == product.key(digest),
            None => queued.split('/').next() == Some(digest),
        };
        let mut inner = self.inner();
        inner.states.retain(|key, _| !wanted(key));
        inner
            .order
            .retain(|(queued, product)| !wanted(&product.key(queued)));
    }

    /// Set the state of a recording that is still wanted.
    fn set(&self, digest: &str, state: State) -> bool {
        match self.inner().states.get_mut(digest) {
            Some(held) => {
                *held = state;
                true
            }
            None => false,
        }
    }

    /// The next recording for this lane; none ends the worker.
    fn take(&self, lane: &Lane) -> Option<(String, Product)> {
        let mut inner = self.inner();
        let found = inner.order.iter().position(|(digest, product)| {
            product.lane() == *lane && !inner.running.contains(&product.key(digest))
        });
        let next = found.and_then(|at| inner.order.remove(at));
        match &next {
            Some((digest, product)) => {
                inner.running.insert(product.key(digest));
            }
            None => {
                if let Some(workers) = inner.workers.get_mut(lane) {
                    *workers = workers.saturating_sub(1);
                }
            }
        }
        next
    }

    fn work(&self, lane: &Lane) {
        while let Some((digest, product)) = self.take(lane) {
            let key = product.key(&digest);
            let made = match product {
                Product::Tokens { backend, card } => self.tokenize(&digest, backend, card),
                Product::Frames { fft_size } => {
                    self.set(&key, State::Running { segments: 0 });
                    frames::make(
                        &self.root,
                        &digest,
                        fft_size,
                        &self.dataset_lock,
                        |segments| self.set(&key, State::Running { segments }),
                    )
                }
            };
            let state = match made {
                Ok(()) => State::Done,
                Err(error) => State::Failed {
                    error: format!("{error:#}"),
                },
            };
            let made = state == State::Done;
            let mut inner = self.inner();
            inner.running.remove(&key);
            // Asked for again meanwhile: it stays queued.
            let queued = inner
                .order
                .iter()
                .any(|(other, product)| product.key(other) == key);
            if let Some(held) = inner.states.get_mut(&key).filter(|_| !queued) {
                *held = state;
            }
            drop(inner);
            // A failed one keeps its audio, so that it can be tried again.
            if made {
                let _guard = self.dataset_lock.blocking_write();
                self.release(&digest);
            }
        }
    }

    /// The server holds audio only until what is learned from it is made: it
    /// goes once nothing more is queued for it. The caller holds the dataset
    /// lock for writing.
    pub(crate) fn release(&self, digest: &str) {
        let inner = self.inner();
        let of_it = |key: &str| key.split('/').next() == Some(digest);
        let mut queued = inner.order.iter();
        if queued.any(|(other, _)| other == digest) || inner.running.iter().any(|key| of_it(key)) {
            return;
        }
        if let Err(error) = dataset_ingest::remove_audio(&self.root, digest) {
            eprintln!("Cannot remove processed audio: {error:#}");
        }
    }

    fn lease(&self, claim: &Claim) -> std::result::Result<Arc<Lease>, Claim> {
        if *claim != Claim::Cpu {
            return Lease::acquire([claim.clone()]).map(Arc::new);
        }
        let mut shared = self
            .processor
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(held) = shared.upgrade() {
            return Ok(held);
        }
        let lease = Arc::new(Lease::acquire([claim.clone()])?);
        *shared = Arc::downgrade(&lease);
        Ok(lease)
    }

    fn encoder_weights(&self) -> Result<Arc<EncodecEncoder>> {
        let mut weights = self.weights.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(held) = weights.as_ref() {
            return Ok(Arc::clone(held));
        }
        let loaded = Arc::new(codec_runtime::load_encoder()?);
        *weights = Some(Arc::clone(&loaded));
        Ok(loaded)
    }

    fn tokenize(&self, digest: &str, backend: Backend, card: u32) -> Result<()> {
        let claim = Claim::on(backend, card);
        let _lease = loop {
            match self.lease(&claim) {
                Ok(lease) => break lease,
                Err(taken) => {
                    let waiting = Some(taken.describe());
                    if !self.set(digest, State::Queued { waiting }) {
                        return Ok(());
                    }
                    thread::sleep(Duration::from_secs(1));
                }
            }
        };
        if !self.set(digest, State::Running { segments: 0 }) {
            return Ok(());
        }
        let weights = self.encoder_weights()?;
        let host: &EncodecEncoder = &weights;
        let device = Device::open(backend, card)?;
        let encoder = device.encoder(host)?;
        let progress = |segments| {
            while claims::generating_on(&claim) {
                thread::sleep(Duration::from_millis(200));
            }
            self.set(digest, State::Running { segments })
        };
        codec_runtime::tokenize_audio(&self.root, digest, &*encoder, &self.dataset_lock, progress)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_goes_once_what_is_learned_from_it_is_made() {
        let root = std::env::temp_dir().join(format!("released-audio-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut wav = hmmly_audio::pcm::header(44_100, 1, 44_100)
            .unwrap()
            .to_vec();
        wav.resize(wav.len() + 176_400, 0);
        let digest = "a".repeat(64);
        let object = root.join("objects/aa").join(&digest);
        std::fs::create_dir_all(root.join("objects/aa")).unwrap();
        std::fs::write(&object, wav).unwrap();
        let queue = Queue::new(root.clone(), Arc::default());
        queue.add(&digest, Product::Frames { fft_size: 1024 });
        for _ in 0..500 {
            if !object.exists() {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        let state = queue.state(&digest, Product::Frames { fft_size: 1024 });
        assert_eq!(state, State::Done);
        assert!(!object.exists());
        let _ = std::fs::remove_dir_all(root);
    }
}
