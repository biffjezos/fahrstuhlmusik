// The heavy work on a recording, off the page's thread. One worker does one
// piece of work, so that its memory goes with it.
import init, { audio_facts as audioFacts, pcm_file as pcmFile } from "./pkg/audio_preprocessor.js";

self.addEventListener("message", async ({ data }) => {
  try {
    await init();
    if (data.planar) {
      const file = pcmFile(data.rate, data.planar, data.channels);
      // Hashed here: the page would have to hold a long recording once more.
      const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", file));
      self.postMessage({ result: {
        payload: new Blob([file], { type: "application/vnd.fahrstuhlmusik.pcm" }),
        sha256: [...digest].map((byte) => byte.toString(16).padStart(2, "0")).join(""),
      } });
    } else {
      self.postMessage({ result: JSON.parse(audioFacts(new Uint8Array(await data.file.arrayBuffer()))) });
    }
  } catch (error) {
    self.postMessage({ error: String(error.message ?? error) });
  }
});
