// Runs the page's upload, so that it goes on when the page is left. The token
// comes with the job and stays in memory: nothing is written to disk.
importScripts("./api.js?v=dev", "./upload.js?v=dev");

let running = false;

async function run(job, port) {
  running = true;
  self.uploadStopped = false;
  try {
    await self.uploadRecordings(job, (event) => port.postMessage(event));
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
  else if (event.data?.type === "STOP") self.uploadStopped = true;
  else if (event.data?.type === "UPLOAD") {
    if (running) port.postMessage({ error: "Another tab is uploading. Wait until it has finished." });
    else event.waitUntil(run(event.data.job, port));
  }
});
