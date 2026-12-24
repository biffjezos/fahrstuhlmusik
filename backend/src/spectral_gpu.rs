//! CUDA kernels of the Spectral model.
use crate::spectral::{Frames, Model};
use anyhow::{anyhow, Result};
use cudarc::{
    driver::{CudaContext, CudaFunction, LaunchConfig, PushKernelArg},
    nvrtc::compile_ptx,
};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

/// One engine for each card a request has chosen, built on first use.
#[derive(Default)]
pub(crate) struct GpuEngines(Mutex<HashMap<u32, Arc<GpuEngine>>>);

impl GpuEngines {
    pub(crate) fn on(&self, card: u32) -> Result<Arc<GpuEngine>> {
        let mut engines = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(engine) = engines.get(&card) {
            return Ok(engine.clone());
        }
        let engine = Arc::new(GpuEngine::new(card)?);
        engines.insert(card, engine.clone());
        Ok(engine)
    }
}

pub(crate) struct GpuEngine {
    context: Arc<CudaContext>,
    _module: Arc<cudarc::driver::CudaModule>,
    train_mean: CudaFunction,
    train_transitions: CudaFunction,
    generate_spectra: CudaFunction,
    synthesize_audio: CudaFunction,
}

impl GpuEngine {
    fn new(card: u32) -> Result<Self> {
        // CUDA max 12.9.2 is required. NVRTC is loaded from the installed CUDA toolkit.
        let context = CudaContext::new(card as usize)
            .map_err(|e| anyhow!("CUDA initialization failed on card {card}: {e}"))?;

        let ptx = compile_ptx(include_str!("kernels.cu"))
            .map_err(|e| anyhow!("NVRTC compilation failed: {e}"))?;

        let module = context.load_module(ptx)?;

        let train_mean = module.load_function("train_mean")?;
        let train_transitions = module.load_function("train_transitions")?;

        let generate_spectra = module.load_function("generate_spectra")?;

        let synthesize_audio = module.load_function("synthesize_audio")?;

        Ok(Self {
            context,
            _module: module,
            train_mean,
            train_transitions,
            generate_spectra,
            synthesize_audio,
        })
    }

    pub(crate) fn train(&self, model: &mut Model, frames: &Frames) -> Result<()> {
        let bins = model.bins;

        let frame_count = frames.count();
        if model.frames_learned > i32::MAX as usize
            || frame_count > i32::MAX as usize - model.frames_learned
        {
            return Err(anyhow!("The cumulative training frame count exceeds the CUDA kernel's supported integer range."));
        }

        let frame_count_i = frame_count as i32;
        let bins_i = bins as i32;
        let old_count = model.frames_learned as i32;

        let stride = (frame_count / 4096).max(1);

        let pair_count = if model.transitions.len() >= 8192 {
            0
        } else {
            ((frame_count - 1).div_ceil(stride)).min(8192 - model.transitions.len())
        };

        let stream = self.context.default_stream();

        // Upload training material to the GPU.
        let frames_dev = stream.clone_htod(&frames.values)?;
        let old_mean_dev = stream.clone_htod(&model.mean)?;

        // GPU mean calculation.
        let mut mean_dev = stream.alloc_zeros::<f32>(bins)?;

        let mut builder = stream.launch_builder(&self.train_mean);

        builder.arg(&mut mean_dev);
        builder.arg(&frames_dev);
        builder.arg(&old_mean_dev);
        builder.arg(&frame_count_i);
        builder.arg(&bins_i);
        builder.arg(&old_count);

        unsafe {
            builder.launch(LaunchConfig::for_num_elems(bins as u32))?;
        }

        // GPU transition calculation.
        if pair_count > 0 {
            let pair_count_i = pair_count as i32;
            let stride_i = stride as i32;

            let mut transitions_dev = stream.alloc_zeros::<f32>(pair_count * bins)?;

            let mut builder = stream.launch_builder(&self.train_transitions);

            builder.arg(&mut transitions_dev);
            builder.arg(&frames_dev);
            builder.arg(&frame_count_i);
            builder.arg(&bins_i);
            builder.arg(&stride_i);
            builder.arg(&pair_count_i);

            unsafe {
                builder.launch(LaunchConfig::for_num_elems(pair_count as u32))?;
            }

            // Only transfer the completed model representation back.
            let new_transitions: Vec<f32> = stream.clone_dtoh(&transitions_dev)?;

            for row in new_transitions.chunks_exact(bins) {
                model.transitions.push(row.to_vec());
            }
        }

        model.mean = stream.clone_dtoh(&mean_dev)?;

        model.frames_learned += frame_count;
        model.version += 1;

        Ok(())
    }

    pub(crate) fn generate(
        &self,
        model: &Model,
        seconds: f32,
        temperature: f32,
    ) -> Result<Vec<f32>> {
        let bins = model.bins;

        let nfft = (bins - 1) * 2;
        let hop = nfft / 4;

        let frame_count = ((seconds * 22050.0) as usize / hop).clamp(8, 110_000);

        let total_samples = frame_count * hop + nfft;

        let bins_i = bins as i32;
        let frames_i = frame_count as i32;
        let nfft_i = nfft as i32;
        let hop_i = hop as i32;
        let transitions_i = model.transitions.len() as i32;

        let stream = self.context.default_stream();

        let mean_dev = stream.clone_htod(&model.mean)?;

        let transitions_flat: Vec<f32> = if model.transitions.is_empty() {
            vec![0.0]
        } else {
            model
                .transitions
                .iter()
                .flat_map(|row| row.iter().copied())
                .collect()
        };

        let transitions_dev = stream.clone_htod(&transitions_flat)?;

        // All generated spectral coefficients are calculated on CUDA.
        let mut spectra_dev = stream.alloc_zeros::<f32>(frame_count * bins)?;

        let mut builder = stream.launch_builder(&self.generate_spectra);

        builder.arg(&mut spectra_dev);
        builder.arg(&mean_dev);
        builder.arg(&transitions_dev);
        builder.arg(&bins_i);
        builder.arg(&frames_i);
        builder.arg(&transitions_i);
        builder.arg(&temperature);

        unsafe {
            builder.launch(LaunchConfig::for_num_elems((frame_count * bins) as u32))?;
        }

        // Inverse spectral reconstruction and overlap-add on CUDA.
        let mut audio_dev = stream.alloc_zeros::<f32>(total_samples)?;

        let samples_i = total_samples as i32;

        let mut builder = stream.launch_builder(&self.synthesize_audio);

        builder.arg(&mut audio_dev);
        builder.arg(&spectra_dev);
        builder.arg(&bins_i);
        builder.arg(&frames_i);
        builder.arg(&nfft_i);
        builder.arg(&hop_i);

        unsafe {
            builder.launch(LaunchConfig::for_num_elems(samples_i as u32))?;
        }

        // Transfer final PCM to the CPU only for WAV serialization.
        Ok(stream.clone_dtoh(&audio_dev)?)
    }
}
