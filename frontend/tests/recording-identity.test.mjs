import test from "node:test";
import assert from "node:assert/strict";
import { FIRST_LIBRARY, itemKey, libraryOf, stateKey } from "../recording-identity.js";
import { createProcessingJob, ProcessingJobRegistry, persistedJob, restorePersistedJob } from "../processing-jobs.js";

test("legacy recordings remain addressable in the Default library", () => {
  const item = { item_id: "same-recording" };
  assert.equal(libraryOf(item), FIRST_LIBRARY);
  assert.equal(itemKey(item), "item:same-recording");
});

test("identical recording IDs in different libraries have distinct keys", () => {
  const a = { library: "A", item_id: "same-recording" };
  const b = { library: "B", item_id: "same-recording" };
  assert.notEqual(itemKey(a), itemKey(b));
  assert.equal(itemKey(a), "item:A\u0000same-recording");
  assert.equal(itemKey(b), "item:B\u0000same-recording");
});

test("each library has independent dataset settings", () => {
  assert.equal(stateKey(FIRST_LIBRARY), "current");
  assert.equal(stateKey("A"), "current:A");
  assert.notEqual(stateKey("A"), stateKey("B"));
});


const backend = (id, url) => ({ id, url, token: `secret-${id}` });

test("job snapshots retain library, backend, settings and recording inputs", () => {
  const metadata = { artist_name: "Original" };
  const recording = {
    item_id: "same-id",
    original_filename: "song.wav",
    sourceFile: new Blob(["audio"]),
    metadata,
    split: "train",
  };
  const settings = { fftSize: 1024, nested: { enabled: true } };
  const job = createProcessingJob({
    id: "job-a",
    library: "Library A",
    recordings: [recording],
    backend: backend("server-a", "https://a.example"),
    settings,
  });

  metadata.artist_name = "Changed";
  settings.nested.enabled = false;
  recording.original_filename = "renamed.wav";

  assert.equal(job.library, "Library A");
  assert.equal(job.inputs[0].metadata.artist_name, "Original");
  assert.equal(job.inputs[0].original_filename, "song.wav");
  assert.equal(job.inputs[0].sourceFile.size, 5);
  assert.equal(job.backend.id, "server-a");
  assert.equal(job.backend.url, "https://a.example");
  assert.equal(job.settings.nested.enabled, true);
});

test("jobs with duplicate recording IDs in different libraries stay distinct", () => {
  const a = createProcessingJob({
    id: "job-a", library: "A", recordings: [{ item_id: "same-id" }],
    backend: backend("server-a", "https://a.example"),
  });
  const b = createProcessingJob({
    id: "job-b", library: "B", recordings: [{ item_id: "same-id" }],
    backend: backend("server-b", "https://b.example"),
  });

  assert.equal(a.inputs[0].item_id, b.inputs[0].item_id);
  assert.equal(a.inputs[0].library, "A");
  assert.equal(b.inputs[0].library, "B");
  assert.notEqual(a.id, b.id);
});

test("cancelling one job never aborts another", () => {
  const registry = new ProcessingJobRegistry();
  const a = registry.add(createProcessingJob({
    id: "job-a", library: "A", recordings: [{ item_id: "a" }],
    backend: backend("server-a", "https://a.example"),
  }));
  const b = registry.add(createProcessingJob({
    id: "job-b", library: "B", recordings: [{ item_id: "b" }],
    backend: backend("server-b", "https://b.example"),
  }));

  assert.equal(registry.cancel(a.id), true);
  assert.equal(a.abortController.signal.aborted, true);
  assert.equal(b.abortController.signal.aborted, false);
  assert.equal(registry.get(b.id), b);
  assert.deepEqual(registry.list().map((job) => job.id), ["job-a", "job-b"]);
});

test("job creation rejects duplicate IDs within one library snapshot", () => {
  assert.throws(() => createProcessingJob({
    id: "bad", library: "A",
    recordings: [{ item_id: "same" }, { item_id: "same" }],
    backend: backend("server-a", "https://a.example"),
  }), /same recording ID twice/);
});


test("persisted job records exclude backend credentials and live file inputs", () => {
  const job = createProcessingJob({
    id: "persist-me",
    library: "Library A",
    recordings: [{ item_id: "track-1", sourceFile: new Blob(["audio"]) }],
    backend: { id: "server-a", url: "https://a.example", token: "never-store-this" },
    settings: { fftSize: 2048 },
  });
  job.status = "running";
  job.progress.set("track-1", { text: "Decoding", done: 2, total: 4 });
  const record = persistedJob(job);
  const serialized = JSON.stringify(record);
  assert.equal(serialized.includes("never-store-this"), false);
  assert.equal(serialized.includes("https://a.example"), false);
  assert.equal("sourceFile" in record, false);
  assert.deepEqual(record.recordingIds, ["track-1"]);
  assert.equal(record.status, "running");
});

test("restored active jobs are marked interrupted, not running", () => {
  const restored = restorePersistedJob({
    id: "recover-me", library: "Library A", recordingIds: ["track-1"],
    status: "running", progress: [["track-1", { text: "Decoding", done: 2, total: 4 }]],
  });
  assert.equal(restored.status, "interrupted");
  assert.equal(restored.currentRecordingId, null);
  assert.equal(restored.progress.get("track-1").done, 2);
});


test("each processing job owns independent upload resume and drop state", () => {
  const make = (id, library) => createProcessingJob({
    id, library, recordings: [{ item_id: "same-id" }],
    backend: backend("server", "https://server.example"),
  });
  const a = make("upload-a", "A");
  const b = make("upload-b", "B");

  a.uploadState.dropped.add("same-id");
  a.uploadState.resume = { sha256: "abc", upload_id: "session-a" };
  a.uploadState.halted = true;

  assert.equal(a.uploadState.dropped.has("same-id"), true);
  assert.equal(b.uploadState.dropped.has("same-id"), false);
  assert.equal(b.uploadState.resume, null);
  assert.equal(b.uploadState.halted, false);
});


test("each processing job starts with an independent read lifecycle", () => {
  const make = (id, library) => createProcessingJob({
    id, library, recordings: [{ item_id: id }],
    backend: backend("server", "https://server.example"),
  });
  const a = make("read-a", "A");
  const b = make("read-b", "B");

  assert.notEqual(a.reading, b.reading);
  assert.equal(typeof a.reading.then, "function");
  assert.equal(typeof b.reading.then, "function");
});


test("each processing job owns independent current-recording and progress state", () => {
  const make = (id, library) => createProcessingJob({
    id, library, recordings: [{ item_id: "same-id" }],
    backend: backend("server", "https://server.example"),
  });
  const a = make("state-a", "A");
  const b = make("state-b", "B");
  a.current = { id: "same-id", abort: new AbortController() };
  a.currentRecordingId = "same-id";
  a.readingNow = "Tokenizing";
  a.progress.set("same-id", { text: "Tokenizing", done: 2, total: 4 });

  assert.equal(b.current, null);
  assert.equal(b.currentRecordingId, null);
  assert.equal(b.readingNow, "");
  assert.equal(b.progress.has("same-id"), false);
  assert.equal(a.current.abort.signal.aborted, false);
  a.current.abort.abort();
  assert.equal(a.current.abort.signal.aborted, true);
  assert.equal(b.current, null);
});
