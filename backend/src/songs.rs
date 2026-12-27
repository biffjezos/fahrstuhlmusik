//! Generated music the server keeps, until the person deletes it. A song's file
//! is named `<model>.<what tells it apart>.wav`.
use crate::{
    files::replace,
    http::{api_error, file_response},
    AppState,
};
use anyhow::{Context, Result};
use axum::{
    extract::{Path as Name, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

/// Every WAV file written here starts with a header of this length.
const HEADER_BYTES: usize = 44;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/songs", get(list))
        .route("/songs/{name}", get(file).delete(remove))
}

fn folder(root: &Path) -> PathBuf {
    root.join("songs")
}

fn safe_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    name.len() <= 200
        && name.ends_with(".wav")
        && !name.starts_with('.')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

/// Keep a whole WAV file as `<model>.<tag>.wav`.
pub(crate) fn keep(root: &Path, model: &str, tag: &str, wav: &[u8]) -> Result<()> {
    let folder = folder(root);
    fs::create_dir_all(&folder)?;
    replace(&folder.join(format!("{model}.{tag}.wav")), |out| {
        Ok(out.write_all(wav)?)
    })
}

/// One WAV file from the samples of several of one format, under the first
/// one's header.
pub(crate) fn joined(parts: &[PathBuf]) -> Result<Vec<u8>> {
    let mut song = Vec::new();
    for part in parts {
        let bytes = fs::read(part)?;
        let skipped = if song.is_empty() { 0 } else { HEADER_BYTES };
        song.extend_from_slice(bytes.get(skipped..).context("A segment without samples.")?);
    }
    let size = u32::try_from(song.len()).context("The song is too long for one WAV file.")?;
    let data = size
        .checked_sub(HEADER_BYTES as u32)
        .context("No segments to join.")?;
    for (at, value) in [(4, size - 8), (40, data)] {
        song.get_mut(at..at + 4)
            .context("A WAV file without a header.")?
            .copy_from_slice(&value.to_le_bytes());
    }
    Ok(song)
}

async fn list(State(s): State<AppState>) -> Response {
    let folder = folder(&s.dataset_dir);
    let listed = tokio::task::spawn_blocking(move || -> Result<Vec<_>> {
        let entries = match fs::read_dir(folder) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error.into()),
        };
        let mut songs = Vec::new();
        for entry in entries {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if !safe_name(&name) {
                continue;
            }
            let facts = entry.metadata()?;
            let made = facts.modified()?.duration_since(UNIX_EPOCH)?.as_secs();
            songs.push((made, name, facts.len()));
        }
        // The newest first.
        songs.sort_by(|a, b| b.cmp(a));
        Ok(songs
            .into_iter()
            .map(|(made, name, bytes)| serde_json::json!({"name": name, "bytes": bytes, "made": made}))
            .collect())
    })
    .await;
    match listed {
        Ok(Ok(songs)) => Json(songs).into_response(),
        Ok(Err(error)) => failed("SONG_LIST_FAILED", &error),
        Err(error) => failed("SONG_LIST_TASK_FAILED", &error.into()),
    }
}

async fn file(State(s): State<AppState>, Name(name): Name<String>) -> Response {
    if !safe_name(&name) {
        return invalid();
    }
    file_response(folder(&s.dataset_dir).join(name), "audio/wav").await
}

async fn remove(State(s): State<AppState>, Name(name): Name<String>) -> Response {
    if !safe_name(&name) {
        return invalid();
    }
    match tokio::fs::remove_file(folder(&s.dataset_dir).join(name)).await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => api_error(
            StatusCode::NOT_FOUND,
            "SONG_NOT_FOUND",
            "That song does not exist.",
        ),
        Err(error) => failed("SONG_DELETE_FAILED", &error.into()),
    }
}

fn invalid() -> Response {
    api_error(
        StatusCode::BAD_REQUEST,
        "INVALID_SONG_NAME",
        "That is not a song's name.",
    )
}

fn failed(code: &'static str, error: &anyhow::Error) -> Response {
    api_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        code,
        format!("{error:#}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_become_one_song() {
        let root = std::env::temp_dir().join(format!("songs-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let parts: Vec<PathBuf> = [b"ab", b"cd"]
            .iter()
            .enumerate()
            .map(|(at, samples)| {
                let mut wav = vec![0; HEADER_BYTES];
                wav.extend_from_slice(*samples);
                let path = root.join(format!("{at}.wav"));
                fs::write(&path, wav).unwrap();
                path
            })
            .collect();
        let song = joined(&parts).unwrap();
        assert_eq!(&song[HEADER_BYTES..], b"abcd");
        assert_eq!(&song[40..44], 4u32.to_le_bytes());
        keep(&root, "model", "1", &song).unwrap();
        assert!(folder(&root).join("model.1.wav").is_file());
        assert!(safe_name("model.1.wav") && !safe_name("../x.wav"));
        fs::remove_dir_all(root).unwrap();
    }
}
