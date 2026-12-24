// Generation in this browser, in a worker of its own.

// Start a song. `onPiece(wav, report)` gets each piece and
// `onEnd(error, stopped)` the end. Returns the function that stops it.
export function browserSong(model, options, onPiece, onEnd) {
  const worker = new Worker("./generate-worker.js?v=dev", { type: "module" });
  let over = false;
  const end = (error, stopped = false) => {
    if (over) return;
    over = true;
    worker.terminate();
    onEnd(error, stopped);
  };
  worker.addEventListener("error", (event) => end(event.message || "the browser could not start the generator"));
  worker.addEventListener("message", ({ data }) => {
    if (data.wav) onPiece(new Blob([data.wav], { type: "audio/wav" }), data.report);
    else end(data.error);
  });
  worker.postMessage({ ...options, model }, [model]);
  return () => end(undefined, true);
}
