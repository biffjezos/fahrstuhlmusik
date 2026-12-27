//! What the page does with recordings and their dataset, done by `hmmly-media`:
//! the upload format, the Spectral model's input, file names and splits.
use hmmly_audio::{
    decode::{video_track, AudioTrack, Decoder, VideoTrack},
    pcm,
};
use hmmly_dataset::{DatasetItem, FilenameKind};
use sha2::{Digest as _, Sha256};
use std::{io::Cursor, sync::Arc};
use wasm_bindgen::prelude::*;

mod library;

fn error(error: impl std::fmt::Display) -> JsError {
    JsError::new(&error.to_string())
}

/// The channels of audio given one after the other.
fn split(planar: &[f32], channels: usize) -> Result<Vec<&[f32]>, JsError> {
    if channels == 0 || planar.is_empty() || !planar.len().is_multiple_of(channels) {
        return Err(JsError::new("The audio does not fit its channel count."));
    }
    Ok(planar.chunks_exact(planar.len() / channels).collect())
}

/// The header of the upload file for `frames` frames of decoded audio; see
/// `hmmly_audio::pcm`.
#[wasm_bindgen]
pub fn pcm_header(sample_rate: u32, channels: usize, frames: f64) -> Result<Vec<u8>, JsError> {
    pcm::header(sample_rate, channels, frames as u64)
        .map(|header| header.to_vec())
        .map_err(error)
}

/// The samples of one piece of the upload file, from the channels one after
/// the other.
#[wasm_bindgen]
pub fn pcm_piece(planar: &[f32], channels: usize) -> Result<Vec<u8>, JsError> {
    pcm::interleave(&split(planar, channels)?).map_err(error)
}

/// A file's bytes, read by more than one reader without copying them.
#[derive(Clone)]
struct Bytes(Arc<Vec<u8>>);

impl AsRef<[u8]> for Bytes {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

fn open(file: Bytes) -> Result<Decoder, JsError> {
    Decoder::from_reader(Cursor::new(file), None).map_err(error)
}

/// Whether the file may be sent to the server as it is: the server's decoder
/// reads it whole and it holds no video, whose picture must not leave this
/// computer. The reason if not, or if this cannot be told.
#[wasm_bindgen]
pub fn check_sendable(file: Vec<u8>) -> Result<(), JsError> {
    let file = Bytes(Arc::new(file));
    if video_track(Cursor::new(file.clone())) != VideoTrack::No {
        return Err(JsError::new("It holds video, or may."));
    }
    // AAC that may be HE-AAC is read without its high band.
    if open(file)?.may_be_he_aac() {
        return Err(JsError::new("It may be HE-AAC."));
    }
    Ok(())
}

/// The AAC track of an MP4 file as an `.aac` stream, copied without decoding it:
/// what may be sent of a video. An error if there is no such track, or if the
/// copy itself may not be sent.
#[wasm_bindgen]
pub fn audio_track(file: Vec<u8>) -> Result<Vec<u8>, JsError> {
    let mut track = AudioTrack::new(Cursor::new(file)).map_err(error)?;
    let mut stream = Vec::new();
    while let Some(piece) = track.next_chunk().map_err(error)? {
        stream.extend_from_slice(&piece);
    }
    check_sendable(stream.clone())?;
    Ok(stream)
}

/// A file's audio, the channels one after the other.
#[wasm_bindgen(getter_with_clone)]
pub struct Audio {
    pub sample_rate: u32,
    pub channels: usize,
    pub planar: Vec<f32>,
    /// AAC that may be HE-AAC, then read without its high band.
    pub may_be_he_aac: bool,
}

/// The audio of a WAV, FLAC, MP3, Ogg Vorbis or AAC file, at its own rate.
#[wasm_bindgen]
pub fn decode_audio(file: Vec<u8>) -> Result<Audio, JsError> {
    let mut decoder = open(Bytes(Arc::new(file)))?;
    let channels = decoder.channels();
    let mut split = vec![Vec::new(); channels];
    while let Some(chunk) = decoder.next_chunk().map_err(error)? {
        for frame in chunk.chunks_exact(channels) {
            for (channel, sample) in split.iter_mut().zip(frame) {
                channel.push(*sample);
            }
        }
    }
    Ok(Audio {
        sample_rate: decoder.sample_rate(),
        may_be_he_aac: decoder.may_be_he_aac(),
        channels,
        planar: split.concat(),
    })
}

/// SHA-256 of a file read piece by piece, in hex.
#[wasm_bindgen]
#[derive(Default)]
pub struct Digest(Sha256);

#[wasm_bindgen]
impl Digest {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&mut self, piece: &[u8]) {
        self.0.update(piece);
    }

    pub fn finish(self) -> String {
        self.0
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}

/// What a track's file name says about it, as a JSON object.
#[wasm_bindgen]
pub fn track_metadata(filename: &str) -> Result<String, JsError> {
    let metadata =
        hmmly_dataset::parse_filename_metadata(filename, FilenameKind::Track).map_err(error)?;
    serde_json::to_string(&metadata).map_err(error)
}

/// A file name without folders, extension, quality tags and upload labels.
#[wasm_bindgen]
pub fn clean_stem(filename: &str) -> String {
    hmmly_dataset::clean_stem(filename)
}

/// The manifest items, given as JSON, with 80/10/10 splits assigned.
#[wasm_bindgen]
pub fn assign_splits(items: &str, seed: &str) -> Result<String, JsError> {
    let mut items: Vec<DatasetItem> = serde_json::from_str(items).map_err(error)?;
    hmmly_dataset::assign_splits(&mut items, seed, 0.8, 0.1, 0.1).map_err(error)?;
    serde_json::to_string(&items).map_err(error)
}
