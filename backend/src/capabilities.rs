//! What this machine can run: GPU memory and the model sizes that fit it.
use crate::generator_architecture::{GeneratorConfig, PRESETS};
use anyhow::{anyhow, Result};
use serde::Serialize;
use std::process::Command;

/// Share of total GPU memory a job may be planned to use.
const USABLE_PERCENT: u64 = 92;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Gpu {
    pub name: String,
    pub memory_total_bytes: u64,
    pub memory_free_bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct PresetPlan {
    pub id: &'static str,
    pub parameter_count: u64,
    pub model_file_bytes: u64,
    pub training_memory_bytes: u64,
    pub generation_memory_bytes: u64,
    pub can_train: bool,
    pub can_generate: bool,
}

#[derive(Debug, Serialize)]
pub struct Capabilities {
    pub gpu: Option<Gpu>,
    pub usable_memory_bytes: Option<u64>,
    pub presets: Vec<PresetPlan>,
    pub note: &'static str,
}

fn parse_gpu(line: &str) -> Option<Gpu> {
    let mut fields = line.rsplitn(3, ',');
    let free: u64 = fields.next()?.trim().parse().ok()?;
    let total: u64 = fields.next()?.trim().parse().ok()?;
    let name = fields.next()?.trim().to_owned();
    Some(Gpu {
        name,
        memory_total_bytes: total << 20,
        memory_free_bytes: free << 20,
    })
}

/// The first GPU, as reported by the driver.
pub fn detect_gpu() -> Option<Gpu> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    parse_gpu(String::from_utf8_lossy(&output.stdout).lines().next()?)
}

fn usable(gpu: &Gpu) -> u64 {
    gpu.memory_total_bytes / 100 * USABLE_PERCENT
}

#[derive(Debug, Clone, Copy)]
pub enum Work {
    Train,
    Generate,
}

/// Refuse a model that cannot fit. Unknown hardware is not refused here; the
/// workers still fail cleanly when memory runs out.
pub fn check_fits(gpu: Option<&Gpu>, config: &GeneratorConfig, work: Work) -> Result<()> {
    let Some(gpu) = gpu else { return Ok(()) };
    let (needed, verb) = match work {
        Work::Train => (config.training_memory_bytes()?, "trained"),
        Work::Generate => (config.generation_memory_bytes()?, "used for generation"),
    };
    if needed > usable(gpu) {
        return Err(anyhow!(
            "This model cannot be {verb} on {}: it needs about {:.1} GB of GPU memory and {:.1} GB is usable. Choose a smaller model size.",
            gpu.name, needed as f64 / 1e9, usable(gpu) as f64 / 1e9
        ));
    }
    Ok(())
}

pub fn report() -> Result<Capabilities> {
    let gpu = detect_gpu();
    let mut presets = Vec::with_capacity(PRESETS.len());
    for id in PRESETS {
        let config = GeneratorConfig::preset(id)?;
        presets.push(PresetPlan {
            id,
            parameter_count: config.parameter_count()?,
            model_file_bytes: config.weight_bytes()?,
            training_memory_bytes: config.training_memory_bytes()?,
            generation_memory_bytes: config.generation_memory_bytes()?,
            can_train: check_fits(gpu.as_ref(), &config, Work::Train).is_ok(),
            can_generate: check_fits(gpu.as_ref(), &config, Work::Generate).is_ok(),
        });
    }
    Ok(Capabilities {
        usable_memory_bytes: gpu.as_ref().map(usable),
        gpu,
        presets,
        note: "Memory figures are estimates and have not been measured on this hardware.",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(gigabytes: u64) -> Gpu {
        parse_gpu(&format!(
            "NVIDIA GeForce, test, {}, {}",
            gigabytes * 1024,
            gigabytes * 1024
        ))
        .unwrap()
    }

    #[test]
    fn plans_by_gpu_memory() {
        assert_eq!(gpu(8).name, "NVIDIA GeForce, test");
        for id in PRESETS {
            let config = GeneratorConfig::preset(id).unwrap();
            assert!(
                check_fits(Some(&gpu(8)), &config, Work::Train).is_ok(),
                "{id} on 8 GB"
            );
        }
        let base = GeneratorConfig::preset("base").unwrap();
        assert!(check_fits(Some(&gpu(4)), &base, Work::Train).is_err());
        assert!(check_fits(
            Some(&gpu(4)),
            &GeneratorConfig::preset("tiny").unwrap(),
            Work::Train
        )
        .is_ok());
        assert!(check_fits(None, &base, Work::Train).is_ok());
    }
}
