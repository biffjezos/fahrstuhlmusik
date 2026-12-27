// Generation and tokenizing in this browser, each in a worker of its own.

const spawn = () => new Worker("./generate-worker.js?v=dev", { type: "module" });
const failed = (event) => event.message || "the browser could not run its model code (too little memory for the file is one cause)";

// What this browser can do: why WebGPU cannot be used (null if it can), the
// input version of the tokens it makes (null if it cannot tell) and the format
// a new model is made in for each backend.
export function detect() {
  return new Promise((resolve) => {
    const worker = spawn();
    const end = (webgpuUnavailable, version = null, precisions = {}) => {
      worker.terminate();
      resolve({ webgpuUnavailable, version, precisions });
    };
    worker.addEventListener("error", (event) => end(failed(event)));
    worker.addEventListener("message", ({ data }) => end(data.error ?? data.webgpuUnavailable, data.version, data.precisions));
    worker.postMessage({ detect: true });
  });
}

export const webgpuUnavailable = () => detect().then((found) => found.webgpuUnavailable);

// The next answer of `worker`.
function answer(worker, message, transfer) {
  const listening = new AbortController();
  return new Promise((resolve, reject) => {
    worker.addEventListener("error", (event) => reject(new Error(failed(event))), { signal: listening.signal });
    worker.addEventListener("message", ({ data }) => (data.error ? reject(new Error(data.error)) : resolve(data)), { signal: listening.signal });
    worker.postMessage(message, transfer);
  }).finally(() => listening.abort());
}

// One question to a worker of its own.
function ask(message, transfer) {
  const worker = spawn();
  return answer(worker, message, transfer).finally(() => worker.terminate());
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

// Makes token files on `backend`, one recording at a time. The CPU encodes one
// second of audio on each core at once, each in a worker of its own that loads
// the encoder once; a GPU needs one. `tokens(pcm, onSecond)` gives a
// recording's token file and the input version it was made for; `close()` ends
// the workers.
export function browserTokenizer(backend) {
  const workers = new Set();
  let pool = null;
  const start = () => {
    const worker = spawn();
    workers.add(worker);
    return worker;
  };
  const end = (worker) => {
    workers.delete(worker);
    worker.terminate();
  };
  const close = () => {
    for (const worker of workers) end(worker);
    pool = null;
  };

  // As many as there are cores; fewer if memory does not allow more.
  async function open() {
    const wanted = backend === "cpu" ? navigator.hardwareConcurrency || 1 : 1;
    const opened = [];
    while (opened.length < wanted) {
      const worker = start();
      try {
        await answer(worker, { open: backend });
      } catch (error) {
        end(worker);
        if (!opened.length) throw error;
        break;
      }
      opened.push(worker);
    }
    return opened;
  }

  async function run(pcm, onSecond) {
    pool ||= await open();
    const splitter = start();
    try {
      const bytes = await pcm.arrayBuffer();
      await answer(splitter, { split: bytes }, [bytes]);
      const ids = [];
      let handed = 0;
      let done = 0;
      // The splitter answers one question at a time, and only when a worker is
      // free, so that no more of the recording is cut than is being encoded.
      let asked = Promise.resolve();
      const take = () => {
        asked = asked.then(async () => {
          const { segment } = await answer(splitter, { next: true });
          return segment && { segment, at: handed++ };
        });
        return asked;
      };
      onSecond(0);
      await Promise.all(pool.map(async (worker) => {
        for (let next = await take(); next; next = await take()) {
          ids[next.at] = (await answer(worker, { segment: next.segment }, next.segment.map((side) => side.buffer))).ids;
          onSecond(++done);
        }
      }));
      const made = await answer(splitter, { assemble: ids });
      return { tokens: new Blob([made.tokens]), token_version: made.version };
    } finally {
      end(splitter);
    }
  }

  return {
    // `signal` ends the workers and the tokenizing in them at once.
    async tokens(pcm, onSecond, signal) {
      const listening = new AbortController();
      try {
        return await new Promise((resolve, reject) => {
          const stop = () => {
            close();
            reject(new Error("Stopped. What is done is kept."));
          };
          if (signal?.aborted) return stop();
          signal?.addEventListener("abort", stop, { signal: listening.signal });
          run(pcm, onSecond).then(resolve, (error) => {
            close();
            reject(error);
          });
        });
      } finally {
        listening.abort();
      }
    },
    close,
  };
}

// Start a song. `onPiece(wav, report)` gets each piece and
// `onEnd(error, stopped)` the end. Returns the function that stops it.
export function browserSong(model, options, onPiece, onEnd, onNote = () => {}) {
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
    if (data.note) onNote(data.note);
    else if (data.wav) onPiece(new Blob([data.wav], { type: "audio/wav" }), data.report);
    else end(data.error);
  });
  worker.postMessage({ ...options, model }, [model]);
  return () => end(undefined, true);
}

// Train in this browser through WebGPU. `onStep(report, model)` gets each step
// and, with a model file, each checkpoint; `onEnd(error, stopped)` the end.
// Returns the function that stops it.
export function browserTrain(job, onStep, onEnd) {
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
    if (data.step) onStep(data.step, data.model);
    else end(data.error);
  });
  worker.postMessage({ train: job }, [job.model, ...job.files]);
  return () => end(undefined, true);
}
