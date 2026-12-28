//! The Transformer's part of a training job: its examples from the recordings'
//! tokens, and its step loop on each backend.
use super::{remove_trained_sources, TrainingJob};
use crate::{
    capabilities::{self, Work},
    claims::{self, Claim},
    codec_runtime, codec_training_data,
    compute::{Backend, Device},
    model_store,
    training::{self, Checkpoints},
};
use anyhow::{anyhow, Context, Result};
use hmmly_compute_cuda::CudaRuntime;
use hmmly_ml_audio::train::{self, CpuTrainer, Data, RunEnd, TrainEngine};
use hmmly_ml_audio_cuda::{CudaTrainer, Matmul};
use hmmly_ml_audio_wgpu::WgpuTrainer;
use serde_json::{json, Value};

/// Why `weights` cannot be trained on the `chosen` devices; nothing if it can.
pub(super) fn check(weights: &[u8], chosen: &[crate::compute::Card]) -> Result<()> {
    let config = model_store::transformer(weights)?.1;
    // Examples are whole chunks with their start token.
    if config.chunk_frames == 0 || config.context_frames <= config.chunk_frames {
        return Err(anyhow!(
            "Training needs a positive chunk_frames value and context_frames larger than the chunk."
        ));
    }
    capabilities::check_fits_all(chosen, &config, Work::Train)
}

impl TrainingJob {
    /// Pack the examples of the current manifest from its items' tokens.
    pub(super) fn prepare(&self) -> Result<Vec<codec_training_data::TrainingExample>> {
        let total = self.manifest.items.len();
        let items = codec_runtime::dataset_tokens(&self.root, &self.manifest, |done| {
            self.status(
                "preparing",
                json!({"items_done": done, "items_total": total}),
            );
            !self.run.cancelled()
        })?;
        let weights = model_store::read(self.store.as_ref(), &self.model_id)?
            .context("The model is no longer stored.")?;
        let (_, config) = model_store::transformer(&weights)?;
        let request = codec_training_data::PrepareRequest {
            items,
            chunk_frames: config.chunk_frames,
        };
        Ok(codec_training_data::prepare(&self.root, &self.manifest, request)?.examples)
    }

    /// The settings as they are on disk now.
    fn settings_now(&self) -> Option<train::Settings> {
        let settings = self.settings_file()?;
        Some(train::Settings {
            epochs: settings.epochs,
            learning_rate: settings.learning_rate as f32,
            checkpoint_every: settings.checkpoint_every,
        })
    }

    pub(super) fn train(&self, prepared: &[codec_training_data::TrainingExample]) -> Result<()> {
        let train_split = training::examples(prepared, "train")?;
        let validation = training::examples(prepared, "validation")?;
        let checkpoints = Checkpoints {
            store: self.store.as_ref(),
            job: &self.job_id,
        };
        let weights = model_store::read(self.store.as_ref(), &self.model_id)?
            .context("The model is no longer stored.")?;
        let (mut model, optimizer) =
            training::starting_point(&weights, &checkpoints, self.resume, |model, source| {
                Ok(train::load_optimizer(model, source)?)
            })?;
        drop(weights);
        if model.model_id() != self.model_id {
            return Err(anyhow!(
                "The checkpoint of this job belongs to the model '{}'.",
                model.model_id()
            ));
        }
        model.set_decode_scale(training::decode_scale(prepared))?;
        let data = Data {
            train: &train_split,
            validation: &validation,
        };
        match self.backend {
            Backend::Cpu => {
                let mut engine = CpuTrainer::new(model, optimizer)?;
                self.run_on(&mut engine, data, &checkpoints, None)
            }
            Backend::Cuda => {
                let runtimes = self
                    .cards
                    .iter()
                    .map(|&card| {
                        CudaRuntime::new(card)
                            .with_context(|| format!("Cannot use CUDA card {card}."))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let matmul = Matmul::best(&runtimes)?;
                let mut engine = CudaTrainer::with_matmul(&runtimes, model, optimizer, matmul)?;
                self.run_on(&mut engine, data, &checkpoints, Some(matmul.name()))
            }
            Backend::Wgpu => {
                let card = *self.cards.first().context("No card was chosen.")?;
                let Device::Wgpu(device) = Device::open(Backend::Wgpu, card)? else {
                    return Err(anyhow!("No Vulkan card."));
                };
                let mut engine = pollster::block_on(WgpuTrainer::new(&device, model, optimizer))?;
                self.run_on(&mut engine, data, &checkpoints, None)
            }
        }
    }

    /// Train on `engine` to the end and publish what it learned.
    fn run_on(
        &self,
        engine: &mut impl TrainEngine,
        data: Data<'_>,
        checkpoints: &Checkpoints<'_>,
        matmul: Option<&'static str>,
    ) -> Result<()> {
        let end = training::run(
            engine,
            data,
            checkpoints,
            // The model library shows what the run has learned so far.
            |model| self.keep_model(model).map(|_| ()),
            || self.settings_now(),
            || self.run.cancelled(),
            || {
                let mut cards = self.cards.iter();
                cards.any(|&card| claims::generating_on(&Claim::on(self.backend, card)))
            },
            |state, mut progress| {
                training::set_field(&mut progress, "matmul", json!(matmul));
                self.status(state, progress)
            },
        )?;
        match end {
            RunEnd::Cancelled => Ok(()),
            RunEnd::Completed { validation_loss } => {
                let steps = engine.steps();
                self.publish(
                    pollster::block_on(engine.snapshot())?.0,
                    json!({"step": steps, "validation_loss": validation_loss}),
                )
            }
        }
    }

    /// Publish the finished weights as the model's next version.
    fn publish(
        &self,
        model: &hmmly_ml_audio::artifact::MusicTransformer,
        mut outcome: Value,
    ) -> Result<()> {
        let version = self.keep_model(model)?;
        training::set_field(&mut outcome, "model_version", json!(version));
        let cleanup = match remove_trained_sources(&self.dataset_lock, &self.root, &self.manifest) {
            Ok(removed) => json!({"completed": true, "removed_objects": removed}),
            Err(error) => json!({"completed": false, "error": format!("{error:#}")}),
        };
        training::set_field(&mut outcome, "source_audio_cleanup", cleanup);
        self.status("running", outcome);
        self.run.complete()
    }

    fn keep_model(&self, model: &hmmly_ml_audio::artifact::MusicTransformer) -> Result<u32> {
        let mut bytes = Vec::new();
        model.save(&mut bytes)?;
        if model_store::transformer(&bytes)?.0 != self.model_id {
            return Err(anyhow!("The trained model does not carry its name."));
        }
        super::keep(self.store.as_ref(), &self.model_id, &bytes)
    }
}
