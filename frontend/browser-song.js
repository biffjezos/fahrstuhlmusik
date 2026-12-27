// Generation and tokenizing in this browser, each in a worker of its own.

const spawn = () => new Worker("./generate-worker.js?v=dev", { type: "module" });
const failed = (event) => event.message || "the browser could not start the generator";

// What this browser can do: why WebGPU cannot be used (null if it can) and the
// input version of the tokens it makes (null if it cannot tell).
export function detect() {
  return new Promise((resolve) => {
    const worker = spawn();
    const end = (webgpuUnavailable, version = null) => {
      worker.terminate();
      resolve({ webgpuUnavailable, version });
    };
    worker.addEventListener("error", (event) => end(failed(event)));
    worker.addEventListener("message", ({ data }) => end(data.error ?? data.webgpuUnavailable, data.version));
    worker.postMessage({ detect: true });
  });
}

export const webgpuUnavailable = () => detect().then((found) => found.webgpuUnavailable);

// One question to a worker of its own, answered once.
function ask(message, transfer) {
  return new Promise((resolve, reject) => {
    const worker = spawn();
    const end = (settle, value) => {
      worker.terminate();
      settle(value);
    };
    worker.addEventListener("error", (event) => end(reject, new Error(failed(event))));
    worker.addEventListener("message", ({ data }) => (data.error ? end(reject, new Error(data.error)) : end(resolve, data)));
    worker.postMessage(message, transfer);
  });
}

// What a model file says about itself, read here without a server.
export async function describeModel(file) {
  const bytes = await file.arrayBuffer();
  return (await ask({ describe: bytes }, [bytes])).info;
}

// The file of a new model, made here without a server.
export async function newModelFile(name, model, precision) {
  return (await ask({ create: { name, model, precision } })).file;
}

// Makes token files on `backend`, one recording at a time, in a worker that
// loads the encoder once. `tokens(pcm, onSecond)` gives a recording's token
// file and the input version it was made for; `close()` ends the worker.
export function browserTokenizer(backend) {
  const worker = spawn();
  return {
    // `signal` ends the worker and the tokenizing in it at once.
    async tokens(pcm, onSecond, signal) {
      const bytes = await pcm.arrayBuffer();
      const listening = new AbortController();
      try {
        return await new Promise((resolve, reject) => {
          const stop = () => {
            worker.terminate();
            reject(new Error("Stopped. What is done is kept."));
          };
          if (signal?.aborted) return stop();
          signal?.addEventListener("abort", stop, { signal: listening.signal });
          worker.addEventListener("error", (event) => reject(new Error(failed(event))), { signal: listening.signal });
          worker.addEventListener("message", ({ data }) => {
            if (data.tokens) resolve({ tokens: new Blob([data.tokens]), token_version: data.version });
            else if (data.error) reject(new Error(data.error));
            else onSecond(data.segments);
          }, { signal: listening.signal });
          worker.postMessage({ backend, pcm: bytes }, [bytes]);
        });
      } finally {
        listening.abort();
      }
    },
    close: () => worker.terminate(),
  };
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
