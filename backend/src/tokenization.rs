//! The server's tokenizing queue: a recording is tokenized while it is being
//! processed, one after the other, so that training only trains.
use crate::{
    claims::{self, Claim, Lease},
    codec_runtime,
    compute::{Backend, Device},
};
use anyhow::{anyhow, Result};
use hmmly_ml_audio::codec::EncodecEncoder;
use serde::Serialize;
use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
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

#[derive(Default)]
struct Inner {
    states: HashMap<String, State>,
    order: VecDeque<(String, Backend, u32)>,
    working: bool,
}

pub(crate) struct Queue {
    inner: Mutex<Inner>,
    root: PathBuf,
    dataset_lock: Arc<RwLock<()>>,
}

impl Queue {
    pub(crate) fn new(root: PathBuf, dataset_lock: Arc<RwLock<()>>) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::default(),
            root,
            dataset_lock,
        })
    }

    fn inner(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn state(&self, digest: &str) -> State {
        if let Some(state) = self.inner().states.get(digest) {
            if *state != State::Done {
                return state.clone();
            }
        }
        if codec_runtime::has_audio_tokens(&self.root, digest) {
            State::Done
        } else {
            State::None
        }
    }

    /// Queue a recording the server holds, unless it is done or queued.
    pub(crate) fn add(self: &Arc<Self>, digest: &str, backend: Backend, card: u32) -> State {
        if codec_runtime::has_audio_tokens(&self.root, digest) {
            return State::Done;
        }
        let mut inner = self.inner();
        if let Some(state @ (State::Queued { .. } | State::Running { .. })) =
            inner.states.get(digest)
        {
            return state.clone();
        }
        let queued = State::Queued { waiting: None };
        inner.states.insert(digest.to_owned(), queued.clone());
        inner.order.push_back((digest.to_owned(), backend, card));
        if !inner.working {
            inner.working = true;
            let queue = Arc::clone(self);
            thread::spawn(move || queue.work());
        }
        queued
    }

    /// Leave a recording out, or stop working on it.
    pub(crate) fn cancel(&self, digest: &str) {
        let mut inner = self.inner();
        inner.states.remove(digest);
        inner.order.retain(|(queued, ..)| queued != digest);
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

    fn work(&self) {
        // Read once for all recordings queued meanwhile.
        let mut weights = None;
        loop {
            let next = {
                let mut inner = self.inner();
                let next = inner.order.pop_front();
                inner.working = next.is_some();
                next
            };
            let Some((digest, backend, card)) = next else {
                return;
            };
            let state = match self.tokenize(&mut weights, &digest, backend, card) {
                Ok(()) => State::Done,
                Err(error) => State::Failed {
                    error: format!("{error:#}"),
                },
            };
            self.set(&digest, state);
        }
    }

    fn tokenize(
        &self,
        weights: &mut Option<EncodecEncoder>,
        digest: &str,
        backend: Backend,
        card: u32,
    ) -> Result<()> {
        let claim = Claim::on(backend, card);
        let _lease = loop {
            match Lease::acquire([claim.clone()]) {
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
        if weights.is_none() {
            *weights = Some(codec_runtime::load_encoder()?);
        }
        let host = weights.as_ref().ok_or_else(|| anyhow!("No encoder."))?;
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
