//! Writing a file so that a reader never finds half of one.
use anyhow::{Context, Result};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Writes beside `path`, under a name no other writer uses, and moves the
/// result there once it is whole. Nothing is left behind if `write` fails.
pub(crate) fn replace(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let parent = path.parent().context("A file without a folder.")?;
    let nonce = COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = parent.join(format!(".{}-{nonce}.tmp", std::process::id()));
    let written = File::create(&temporary)
        .map_err(anyhow::Error::from)
        .and_then(|file| {
            let mut sink = BufWriter::new(file);
            write(&mut sink)?;
            sink.flush()?;
            Ok(fs::rename(&temporary, path)?)
        });
    if written.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    written
}
