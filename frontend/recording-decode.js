// The one way a recording is decoded in this browser, for every format and every
// model: by the decoder the server also has, in a worker. The browser's own
// decoder is used only for what that one refuses (HE-AAC, Opus, more than two
// channels) or may read without the high band (AAC that may be HE-AAC).

// One piece of work in a worker of its own, so that the page stays responsive.
export function inBackground(message, moved = []) {
  const background = new Worker("./recordings-worker.js?v=dev", { type: "module" });
  return new Promise((resolve, reject) => {
    background.onerror = (event) => reject(new Error(event.message || "the browser could not start the worker"));
    background.onmessage = ({ data }) => (data.error ? reject(new Error(data.error)) : resolve(data.result));
    background.postMessage(message, moved);
  }).finally(() => background.terminate());
}

// What of the file may go to the server undecoded: all of it if the server can
// read it and it holds no video, else its audio track, copied out as it is.
// null if neither: then it is decoded here and only the audio is sent.
export const sendable = (file) => inBackground({ sendable: file })
  .then((found) => (found.whole ? { blob: file, copied: false } : { blob: found.track, copied: true }), () => null);

// The samples are copied in pieces, so that the page answers in between.
const COPY_SAMPLES = 1 << 22;

async function browserDecode(context, file) {
  const buffer = await context.decodeAudioData(await file.arrayBuffer());
  const planar = new Float32Array(buffer.length * buffer.numberOfChannels);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const channel = buffer.getChannelData(c);
    for (let at = 0; at < buffer.length; at += COPY_SAMPLES) {
      planar.set(channel.subarray(at, at + COPY_SAMPLES), c * buffer.length + at);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }
  return { planar, rate: buffer.sampleRate, channels: buffer.numberOfChannels };
}

// The audio of a file: the channels one after the other, their rate and number,
// and `note` if something is to be said about it.
export async function decodeRecording(context, file) {
  let audio = null;
  let reason = "it may be HE-AAC";
  try {
    audio = await inBackground({ decode: file });
    if (!audio.mayBeHeAac) return audio;
  } catch (error) {
    reason = error.message;
  }
  try {
    return await browserDecode(context, file);
  } catch (error) {
    if (audio) return { ...audio, note: "it may be HE-AAC, which this browser cannot read: if so, its high band is missing" };
    throw new Error(`This file cannot be decoded: ${reason}; the browser: ${error.message || "no reason given"}.`);
  }
}
