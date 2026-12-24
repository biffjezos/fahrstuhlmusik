const DB_NAME = "fahrstuhlmusik-dataset-workspace";
const STORE = "workspace";
let uploadRunning = false;

function openWorkspace() {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open(DB_NAME, 1);
    open.onupgradeneeded = () => open.result.createObjectStore(STORE);
    open.onerror = () => reject(open.error);
    open.onsuccess = () => resolve(open.result);
  });
}
async function readWorkspace() {
  const db = await openWorkspace();
  return new Promise((resolve, reject) => {
    const get = db.transaction(STORE, "readonly").objectStore(STORE).get("current");
    get.onsuccess = () => { const value = get.result || {}; db.close(); resolve(value); };
    get.onerror = () => { db.close(); reject(get.error); };
  });
}
async function writeWorkspace(value) {
  const db = await openWorkspace();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).put(value, "current");
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onerror = () => { db.close(); reject(tx.error); };
  });
}
async function report(message, bad = false) {
  const clients = await self.clients.matchAll({type:"window", includeUncontrolled:true});
  for (const client of clients) client.postMessage({type:"DATASET_UPLOAD_STATUS", message, bad});
}
async function responseError(response) {
  const raw = await response.text();
  let detail = raw;
  try {
    const parsed = JSON.parse(raw);
    detail = parsed?.error?.message || parsed?.message || raw;
  } catch {
    // Not JSON: the text itself is the detail.
  }
  return new Error(`${response.status} ${response.statusText}: ${detail || "Request failed"}`);
}
async function request(queue, path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (queue.token) headers.set("Authorization", `Bearer ${queue.token}`);
  const response = await fetch(`${queue.backend}${path}`, {...options, headers});
  if (!response.ok) throw await responseError(response);
  if (response.status === 204) return null;
  return response.json();
}
async function saveQueue(state, queue) {
  state.uploadQueue = queue;
  await writeWorkspace(state);
}
async function scheduleRetry() {
  try {
    if (self.registration.sync) await self.registration.sync.register("fahrstuhlmusik-dataset-upload");
  } catch {
    // Without background sync the page starts the upload again.
  }
}
async function runDatasetUpload() {
  if (uploadRunning) return;
  uploadRunning = true;
  try {
    let state = await readWorkspace();
    let queue = state.uploadQueue;
    if (!queue || !Array.isArray(queue.manifest?.items)) return;
    queue.status = "running";
    queue.lastStartedAt = Date.now();
    await saveQueue(state, queue);
    const total = queue.manifest.items.length;
    for (; queue.nextIndex < total; ) {
      const item = queue.manifest.items[queue.nextIndex];
      const itemPath = `/datasets/${encodeURIComponent(queue.manifest.dataset_id)}/items/${encodeURIComponent(item.item_id)}`;
      const availability = await request(queue, `${itemPath}/availability`);
      if (availability.available) {
        queue.nextIndex++;
        queue.uploadId = null;
        queue.offset = 0;
        await saveQueue(state, queue);
        await report(`Already on server · reused ${queue.nextIndex}/${total} · ${item.item_id}; skipped transfer.`);
        continue;
      }
      const source = (state.items || []).find(entry => entry.item_id === item.item_id);
      const blob = source?.payload;
      if (!(blob instanceof Blob)) throw new Error(`Prepared PCM data is missing for ${item.item_id}.`);
      if (!queue.uploadId) {
        const session = await request(queue, `${itemPath}/uploads`, {method:"POST"});
        queue.uploadId = session.upload_id;
        queue.offset = Number(session.offset || 0);
        queue.chunkSize = Number(session.chunk_size);
        await saveQueue(state, queue);
      }
      const uploadPath = `${itemPath}/uploads/${encodeURIComponent(queue.uploadId)}`;
      let progress = await request(queue, uploadPath);
      queue.offset = Number(progress.offset || 0);
      queue.chunkSize = Number(progress.chunk_size || queue.chunkSize || 4 * 1024 * 1024);
      while (queue.offset < blob.size) {
        const end = Math.min(queue.offset + queue.chunkSize, blob.size);
        const headers = {"Content-Type":"application/octet-stream","Upload-Offset":String(queue.offset)};
        try {
          progress = await request(queue, `${uploadPath}/chunks`, {
            method:"PUT", headers, body:blob.slice(queue.offset, end)
          });
          queue.offset = Number(progress.offset);
        } catch (error) {
          if (String(error.message).startsWith("409")) {
            progress = await request(queue, uploadPath);
            queue.offset = Number(progress.offset);
            continue;
          }
          throw error;
        }
        await saveQueue(state, queue);
        await report(`Uploading ${queue.nextIndex + 1}/${total} · ${item.item_id} · ${(queue.offset / 1048576).toFixed(1)} / ${(blob.size / 1048576).toFixed(1)} MB`);
      }
      await request(queue, `${uploadPath}/complete`, {method:"POST"});
      queue.nextIndex++;
      queue.uploadId = null;
      queue.offset = 0;
      await saveQueue(state, queue);
    }
    state.uploadComplete = true;
    state.uploadQueue = null;
    await writeWorkspace(state);
    await report(`Dataset ready · ${total} audio file(s) uploaded or reused and SHA-256 verified.`);
  } catch (error) {
    try {
      const state = await readWorkspace();
      if (state.uploadQueue) {
        state.uploadQueue.status = "pending";
        state.uploadQueue.lastError = error.message;
        await writeWorkspace(state);
      }
    } catch (writeError) {
      await report(`Could not record the pause: ${writeError.message}`, true);
    }
    await scheduleRetry();
    await report(`Upload paused: ${error.message}`, true);
  } finally {
    uploadRunning = false;
  }
}
self.addEventListener("install", event => event.waitUntil(self.skipWaiting()));
self.addEventListener("activate", event => event.waitUntil(self.clients.claim()));
self.addEventListener("message", event => {
  if (event.data?.type === "START_DATASET_UPLOAD") event.waitUntil(runDatasetUpload());
});
self.addEventListener("sync", event => {
  if (event.tag === "fahrstuhlmusik-dataset-upload") event.waitUntil(runDatasetUpload());
});
