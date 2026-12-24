//! The installed-GPU check: runs hmmly-ml's CUDA check on every card and keeps
//! its result lines, unchanged, as one log entry. The client sends no input.
use crate::{
    capabilities,
    http::{api_error, authorized, unauthorized},
    transformer::GpuLease,
    AppState,
};
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::json;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
};

static RUNNING: AtomicBool = AtomicBool::new(false);
static CANCEL: AtomicBool = AtomicBool::new(false);
/// Outcome of the last finished check; unknown after a restart.
static PASSED: Mutex<Option<bool>> = Mutex::new(None);

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/diagnostics/gpu-check", get(report).post(start))
        .route("/diagnostics/gpu-check/cancel", post(cancel))
        .route("/diagnostics/gpu-load", get(load))
}

fn log_path(dataset_dir: &Path) -> PathBuf {
    dataset_dir.join("diagnostics/gpu-check.log")
}

fn set_passed(value: Option<bool>) {
    *PASSED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = value;
}

/// Run `check` on its own thread, holding the GPU until it returns. Its lines
/// replace the previous log entry.
fn run(
    lease: GpuLease,
    path: PathBuf,
    check: impl FnOnce(&AtomicBool, &mut dyn FnMut(&str)) -> bool + Send + 'static,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    fs::create_dir_all(path.parent().unwrap_or(&path))?;
    let mut file = fs::File::create(&path)?;
    CANCEL.store(false, Ordering::Release);
    RUNNING.store(true, Ordering::Release);
    set_passed(None);
    let thread = std::thread::Builder::new()
        .name("gpu-check".into())
        .spawn(move || {
            let _lease = lease;
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                check(&CANCEL, &mut |line| {
                    if let Err(error) = writeln!(file, "{line}") {
                        eprintln!("GPU check log: {error}");
                    }
                })
            }));
            if outcome.is_err() {
                let _ = writeln!(file, "GPU check stopped unexpectedly.");
            }
            set_passed(Some(outcome.unwrap_or(false)));
            RUNNING.store(false, Ordering::Release);
        });
    if thread.is_err() {
        RUNNING.store(false, Ordering::Release);
    }
    thread
}

async fn start(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized();
    }
    let Some(lease) = GpuLease::acquire() else {
        return api_error(
            StatusCode::CONFLICT,
            "GPU_BUSY",
            "The GPU is busy with another job or check.",
        );
    };
    let started = run(lease, log_path(&state.dataset_dir), |cancel, log| {
        hmmly_ml_audio_cuda::check::check_all(cancel, log).passed()
    });
    match started {
        Ok(_) => (StatusCode::ACCEPTED, Json(json!({"running": true}))).into_response(),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "GPU_CHECK_FAILED",
            format!("Cannot start the GPU check: {error}"),
        ),
    }
}

async fn report(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized();
    }
    // Read the state before the log, so "finished" never comes with a partial log.
    let running = RUNNING.load(Ordering::Acquire);
    let passed = *PASSED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let log = fs::read_to_string(log_path(&state.dataset_dir)).unwrap_or_default();
    Json(json!({"running": running, "passed": passed, "log": log})).into_response()
}

/// Utilization, memory, temperature and power of the card in use.
async fn load(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized();
    }
    match tokio::task::spawn_blocking(capabilities::gpu_load).await {
        Ok(Some(load)) => Json(load).into_response(),
        _ => api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "GPU_LOAD_UNAVAILABLE",
            "The driver does not report the GPU's load.",
        ),
    }
}

async fn cancel(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized();
    }
    CANCEL.store(true, Ordering::Release);
    StatusCode::NO_CONTENT.into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_lines_unchanged_and_holds_the_gpu_while_running() {
        let _serial = crate::transformer::GPU_TESTS.lock().unwrap();
        let root = std::env::temp_dir().join(format!("gpu-check-{}", std::process::id()));
        let path = log_path(&root);
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let lease = GpuLease::acquire().expect("GPU is free");
        let thread = run(lease, path.clone(), move |_, log| {
            log("card 0: example  PASS");
            wait.recv().is_ok()
        })
        .unwrap();
        assert!(GpuLease::acquire().is_none());
        go.send(()).unwrap();
        thread.join().unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "card 0: example  PASS\n"
        );
        assert_eq!(*PASSED.lock().unwrap(), Some(true));
        assert!(GpuLease::acquire().is_some());
        fs::remove_dir_all(root).unwrap();
    }
}
