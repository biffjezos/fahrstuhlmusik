//! Recording library files, read and written with `hmmly-library`. The page
//! hands over the file piece by piece.
use crate::error;
use hmmly_codec_tokens::TokenFile;
use hmmly_library::{Entry, Index, Stored};
use wasm_bindgen::prelude::*;

/// The bytes to read first: no header is longer.
#[wasm_bindgen]
pub fn library_header_bytes() -> usize {
    hmmly_library::MAX_HEADER_BYTES
}

/// The start of a library file called `name`.
#[wasm_bindgen]
pub fn library_header(name: &str) -> Result<Vec<u8>, JsError> {
    hmmly_library::header(name).map_err(error)
}

/// One recording of a library: its description as a JSON object and its token
/// file.
#[wasm_bindgen]
pub fn library_record(entry: &str, tokens: &[u8]) -> Result<Vec<u8>, JsError> {
    let entry: Entry = serde_json::from_str(entry).map_err(error)?;
    let tokens = TokenFile::read(tokens).map_err(error)?;
    hmmly_library::record(&entry, &tokens).map_err(error)
}

/// A library file being loaded: `end` says where the next record starts, its
/// first four bytes say how long its metadata is, `add` takes the metadata and
/// `verify` the tokens.
#[wasm_bindgen]
pub struct LibraryReader {
    index: Index,
    name: String,
}

#[wasm_bindgen]
impl LibraryReader {
    /// `start` is the file's first [`library_header_bytes`] bytes, or all of a
    /// shorter file.
    #[wasm_bindgen(constructor)]
    pub fn new(start: &[u8]) -> Result<LibraryReader, JsError> {
        let (name, header) = hmmly_library::read_header(start).map_err(error)?;
        Ok(Self {
            index: Index::new(header),
            name,
        })
    }

    #[wasm_bindgen(getter)]
    pub fn name(&self) -> String {
        self.name.clone()
    }

    pub fn end(&self) -> f64 {
        self.index.end() as f64
    }

    pub fn metadata_len(&self, start: &[u8]) -> Result<usize, JsError> {
        let start = <[u8; 4]>::try_from(start).map_err(error)?;
        hmmly_library::metadata_len(start).map_err(error)
    }

    /// Takes the next record and returns, as a JSON object, its description and
    /// where its token file is.
    pub fn add(&mut self, metadata: &[u8]) -> Result<String, JsError> {
        self.index
            .add(Stored::read(metadata).map_err(error)?)
            .map_err(error)?;
        let placed = self
            .index
            .records()
            .last()
            .ok_or_else(|| error("No record."))?;
        let tokens = placed.tokens();
        Ok(serde_json::json!({
            "entry": placed.stored.entry(),
            "tokens_start": tokens.start,
            "tokens_end": tokens.end,
        })
        .to_string())
    }

    /// Fails unless `tokens` is the whole, undamaged token file of the record
    /// added last.
    pub fn verify(&self, tokens: &[u8]) -> Result<(), JsError> {
        let placed = self
            .index
            .records()
            .last()
            .ok_or_else(|| error("No record."))?;
        placed.stored.tokens(tokens).map_err(error)?;
        Ok(())
    }

    /// Fails for a file that is cut off.
    pub fn finish(&self, file_size: f64) -> Result<(), JsError> {
        self.index.finish(file_size as u64).map_err(error)
    }
}
