// A recording library file: the recordings' descriptions and tokens, to be
// loaded again instead of preprocessing them anew.
import { library_header as header, library_record as record, LibraryReader } from "./pkg/audio_preprocessor.js";

// Name length, magic and the longest name of a library.
const HEADER_BYTES = 268;

const bytes = async (file, start, end) => new Uint8Array(await file.slice(start, end).arrayBuffer());

// The file of `recordings`, each with its `entry` and its token file.
export async function writeLibrary(name, recordings) {
  const parts = [header(name)];
  for (const { entry, tokens } of recordings) {
    parts.push(record(JSON.stringify(entry), new Uint8Array(await tokens.arrayBuffer())));
  }
  return new Blob(parts, { type: "application/octet-stream" });
}

// The library's name and recordings, every one checked; a damaged or cut off
// file fails as a whole.
export async function readLibrary(file) {
  const reader = new LibraryReader(await bytes(file, 0, HEADER_BYTES));
  try {
    const recordings = [];
    while (reader.end() < file.size) {
      const start = reader.end();
      const length = reader.metadata_len(await bytes(file, start, start + 4));
      const found = JSON.parse(reader.add(await bytes(file, start + 4, start + 4 + length)));
      const tokens = file.slice(found.tokens_start, found.tokens_end);
      reader.verify(new Uint8Array(await tokens.arrayBuffer()));
      recordings.push({ entry: found.entry, tokens });
    }
    reader.finish(file.size);
    return { name: reader.name, recordings };
  } finally {
    reader.free();
  }
}
