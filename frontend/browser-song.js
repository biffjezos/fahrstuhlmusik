// Generation in this browser: the EnCodec weights it needs and the worker.

// The publisher's file; `hmmly-ml` accepts only this one.
const CODEC_URL = "https://huggingface.co/facebook/encodec_48khz/resolve/main/model.safetensors";

// Downloaded once, then kept by the browser.
async function codecWeights() {
  const cache = await caches.open("encodec");
  let response = await cache.match(CODEC_URL);
  if (!response) {
    response = await fetch(CODEC_URL);
    if (!response.ok) throw new Error(`HTTP ${response.status} for the EnCodec weights`);
    await cache.put(CODEC_URL, response.clone());
  }
  return response.arrayBuffer();
}

// Start a song. `onPiece(wav, frames)` gets each piece and `onEnd(error)` the
// end. Returns the function that stops it.
export function browserSong(model, options, onPiece, onEnd) {
  let worker = null;
  let stopped = false;
  const end = (error) => {
    if (stopped) return;
    stopped = true;
    worker?.terminate();
    onEnd(error);
  };
  (async () => {
    const codec = await codecWeights();
    if (stopped) return;
    worker = new Worker("./generate-worker.js?v=dev", { type: "module" });
    worker.addEventListener("error", (event) => end(event.message || "the browser could not start the generator"));
    worker.addEventListener("message", ({ data }) => {
      if (data.wav) onPiece(new Blob([data.wav], { type: "audio/wav" }), data.frames);
      else end(data.error);
    });
    worker.postMessage({ ...options, model, codec }, [model, codec]);
  })().catch((error) => end(error.message));
  return () => end();
}
