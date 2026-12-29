// Runs independent uploads in the service worker so each job can resume
// while the page is open or after a worker restart. Credentials remain in memory.
importScripts("./api.js?v=dev", "./upload.js?v=dev");

const jobs = new Map();

async function run(job, port) {
  const jobId = job.jobId;
  const state = { stopped: false, dropped: new Set() };
  const halt = {
    stopped: () => state.stopped,
    dropped: (id) => state.dropped.has(id),
  };
  jobs.set(jobId, state);
  try {
    await self.uploadRecordings(job, (event) => port.postMessage({ jobId, ...event }), halt);
    port.postMessage({ jobId, done: true });
  } catch (error) {
    port.postMessage({ jobId, error: error.message });
  } finally {
    if (jobs.get(jobId) === state) jobs.delete(jobId);
  }
}

self.addEventListener("install", (event) => event.waitUntil(self.skipWaiting()));
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));
self.addEventListener("message", (event) => {
  const [port] = event.ports;
  const message = event.data || {};
  const state = jobs.get(message.jobId);
  if (message.type === "ALIVE") port.postMessage({ jobId: message.jobId, running: !!state });
  else if (message.type === "STOP" && state) state.stopped = true;
  else if (message.type === "DROP" && state) state.dropped.add(message.id);
  else if (message.type === "UPLOAD") {
    if (!message.jobId) port.postMessage({ error: "An upload job ID is required." });
    else if (state) port.postMessage({ jobId: message.jobId, error: "This upload job is already running." });
    else event.waitUntil(run(message.job, port));
  }
});
