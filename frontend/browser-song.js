// Generation in this browser, in a worker of its own.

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
