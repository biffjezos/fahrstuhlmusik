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

/// What the first GPU is doing now. A value the driver does not report is
/// left out.
#[derive(Debug, Serialize, PartialEq)]
pub struct GpuLoad {
    pub utilization_percent: Option<f64>,
    pub memory_used_bytes: Option<u64>,
    pub memory_total_bytes: Option<u64>,
    pub temperature_celsius: Option<f64>,
    pub power_watts: Option<f64>,
}

fn parse_load(line: &str) -> GpuLoad {
    let mut fields = line
        .split(',')
        .map(|field| field.trim().parse::<f64>().ok());
    let mut next = || fields.next().flatten();
    let utilization_percent = next();
    let mebibytes = |value: Option<f64>| value.map(|v| (v as u64) << 20);
    GpuLoad {
        utilization_percent,
        memory_used_bytes: mebibytes(next()),
        memory_total_bytes: mebibytes(next()),
        temperature_celsius: next(),
        power_watts: next(),
    }
}

pub fn gpu_load() -> Option<GpuLoad> {
    let line = query_gpu("utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw")?;
    Some(parse_load(&line))
}

/// One `nvidia-smi` query of the first GPU.
fn query_gpu(fields: &str) -> Option<String> {
    let output = Command::new("nvidia-smi")
        .args([
            &format!("--query-gpu={fields}"),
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
            .next()?
            .to_owned(),
    )
}

/// The first GPU, as reported by the driver.
pub fn detect_gpu() -> Option<Gpu> {
    parse_gpu(&query_gpu("name,memory.total,memory.free")?)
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

    #[test]
    fn reads_the_load_and_leaves_out_what_is_not_reported() {
        let load = parse_load("98, 6100, 8192, 71, [N/A]");
        assert_eq!(load.utilization_percent, Some(98.0));
        assert_eq!(load.memory_used_bytes, Some(6100 << 20));
        assert_eq!(load.memory_total_bytes, Some(8192 << 20));
        assert_eq!(load.temperature_celsius, Some(71.0));
        assert_eq!(load.power_watts, None);
    }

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
