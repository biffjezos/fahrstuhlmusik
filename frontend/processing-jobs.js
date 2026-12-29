// In-memory processing contexts. A context owns the inputs and controls for
// one run; callers must not consult the currently displayed library after
// creating it.
const RECORDING_FIELDS = [
  "item_id",
  "sourceFile",
  "original_filename",
  "source_sha256",
  "metadata",
  "split",
  "provenance",
  "rights_basis",
  "token_version",
];

function snapshotRecording(recording, library) {
  if (!recording || typeof recording.item_id !== "string" || !recording.item_id) {
    throw new TypeError("Every processing input must have a recording ID.");
  }
  const snapshot = { library };
  for (const field of RECORDING_FIELDS) {
    if (recording[field] !== undefined) {
      snapshot[field] = field === "metadata" ? structuredClone(recording[field]) : recording[field];
    }
  }
  return Object.freeze(snapshot);
}

function freezeCopy(value) {
  const copy = structuredClone(value);
  const freeze = (entry) => {
    if (entry && typeof entry === "object" && !Object.isFrozen(entry)) {
      Object.values(entry).forEach(freeze);
      Object.freeze(entry);
    }
    return entry;
  };
  return freeze(copy);
}

// Backend credentials are deliberately retained only in this live context.
// Persistence code must serialize an explicit allow-list, never this object.
export function createProcessingJob({ id = globalThis.crypto?.randomUUID?.(), library, recordings, backend, settings }) {
  if (!id) throw new Error("A stable processing job ID is required.");
  if (typeof library !== "string" || !library) throw new TypeError("A library name is required.");
  if (!Array.isArray(recordings) || !recordings.length) throw new TypeError("A processing job needs at least one recording.");
  if (!backend || typeof backend !== "object" || !backend.id || !backend.url) {
    throw new TypeError("A processing backend snapshot with an ID and URL is required.");
  }

  const inputs = recordings.map((recording) => snapshotRecording(recording, library));
  const ids = inputs.map((recording) => recording.item_id);
  if (new Set(ids).size !== ids.length) throw new Error("A job cannot contain the same recording ID twice.");

  return {
    id,
    library,
    recordingIds: Object.freeze([...ids]),
    inputs: Object.freeze(inputs),
    backend: freezeCopy(backend),
    settings: freezeCopy(settings || {}),
    abortController: new AbortController(),
    status: "queued",
    currentRecordingId: null,
    current: null,
    readingNow: "",
    progress: new Map(),
    uploadState: { resume: null, halted: false, dropped: new Set() },
    reading: Promise.resolve(),
    createdAt: Date.now(),
  };
}

export class ProcessingJobRegistry {
  #jobs = new Map();

  add(job) {
    if (this.#jobs.has(job.id)) throw new Error(`Processing job ${job.id} already exists.`);
    this.#jobs.set(job.id, job);
    return job;
  }

  get(id) {
    return this.#jobs.get(id);
  }

  list() {
    return [...this.#jobs.values()];
  }

  cancel(id, reason = "Stopped by user") {
    const job = this.#jobs.get(id);
    if (!job || job.abortController.signal.aborted) return false;
    job.abortController.abort(reason);
    job.status = "stopping";
    return true;
  }

  remove(id) {
    return this.#jobs.delete(id);
  }
}


// Durable metadata is deliberately an allow-list. In particular, backend URLs,
// access tokens, Blobs, and source files never leave the live job context.
export function persistedJob(job) {
  return {
    id: job.id,
    library: job.library,
    recordingIds: [...job.recordingIds],
    settings: structuredClone(job.settings),
    status: job.status,
    currentRecordingId: job.currentRecordingId,
    progress: [...job.progress.entries()].map(([id, value]) => [id, { ...value }]),
    createdAt: job.createdAt,
    updatedAt: Date.now(),
  };
}

// A page reload ends the in-memory work. Restore it as interrupted, never as
// running, and require an explicit retry by the user.
export function restorePersistedJob(record) {
  if (!record || typeof record.id !== "string" || typeof record.library !== "string" ||
      !Array.isArray(record.recordingIds) || !record.recordingIds.every((id) => typeof id === "string")) {
    throw new TypeError("Invalid persisted processing job.");
  }
  return {
    ...record,
    status: ["completed", "failed", "cancelled"].includes(record.status) ? record.status : "interrupted",
    currentRecordingId: null,
    progress: new Map(Array.isArray(record.progress) ? record.progress : []),
  };
}
