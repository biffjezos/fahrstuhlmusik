// Generation and tokenizing in this browser, each in a worker of its own.

const spawn = () => new Worker("./generate-worker.js?v=dev", { type: "module" });
const failed = (event) => event.message || "the browser could not start the generator";

// Why WebGPU cannot be used here; null if it can.
export function webgpuUnavailable() {
  return new Promise((resolve) => {
    const worker = spawn();
    const end = (reason) => {
      worker.terminate();
      resolve(reason);
    };
    worker.addEventListener("error", (event) => end(failed(event)));
    worker.addEventListener("message", ({ data }) => end(data.error ?? data.webgpuUnavailable));
    worker.postMessage({ detect: true });
  });
}

// The token file of one recording's upload file, and the input version it was
// made for. `onSecond(done)` hears how far it is.
export async function browserTokens(backend, pcm, onSecond) {
  const bytes = await pcm.arrayBuffer();
  const worker = spawn();
  try {
    return await new Promise((resolve, reject) => {
      worker.addEventListener("error", (event) => reject(new Error(failed(event))));
      worker.addEventListener("message", ({ data }) => {
        if (data.tokens) resolve({ tokens: new Blob([data.tokens]), token_version: data.version });
        else if (data.error) reject(new Error(data.error));
        else onSecond(data.segments);
      });
      worker.postMessage({ backend, pcm: bytes }, [bytes]);
    });
  } finally {
    worker.terminate();
  }
}

// Start a song. `onPiece(wav, report)` gets each piece and
// `onEnd(error, stopped)` the end. Returns the function that stops it.
export function browserSong(model, options, onPiece, onEnd) {
  const worker = spawn();
  let over = false;
  const end = (error, stopped = false) => {
    if (over) return;
    over = true;
    worker.terminate();
    onEnd(error, stopped);
  };
  worker.addEventListener("error", (event) => end(failed(event)));
  worker.addEventListener("message", ({ data }) => {
    if (data.wav) onPiece(new Blob([data.wav], { type: "audio/wav" }), data.report);
    else end(data.error);
  });
  worker.postMessage({ ...options, model }, [model]);
  return () => end(undefined, true);
}
