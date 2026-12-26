// Runs the page's upload, so that it goes on when the page is left. The token
// comes with the job and stays in memory: nothing is written to disk.
importScripts("./api.js?v=dev", "./upload.js?v=dev");

let running = false;
// What the page has asked to leave out of the upload that runs.
let stopped = false;
const dropped = new Set();
const halt = { stopped: () => stopped, dropped: (id) => dropped.has(id) };

async function run(job, port) {
  running = true;
  stopped = false;
  dropped.clear();
  try {
    await self.uploadRecordings(job, (event) => port.postMessage(event), halt);
    port.postMessage({ done: true });
  } catch (error) {
    port.postMessage({ error: error.message });
  } finally {
    running = false;
  }
}

self.addEventListener("install", (event) => event.waitUntil(self.skipWaiting()));
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));
self.addEventListener("message", (event) => {
  const [port] = event.ports;
  if (event.data?.type === "ALIVE") port.postMessage({ running });
  else if (event.data?.type === "STOP") stopped = true;
  else if (event.data?.type === "DROP") dropped.add(event.data.id);
  else if (event.data?.type === "UPLOAD") {
    if (running) port.postMessage({ error: "Another tab is uploading. Wait until it has finished." });
    else event.waitUntil(run(event.data.job, port));
  }
});
