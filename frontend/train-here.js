// Training in this browser, through WebGPU: the model is the one of this name
// kept here, or a new one, and each checkpoint replaces it.
import { browserTrain, newModelFile } from "./browser-song.js?v=dev";
import { browserData } from "./datasets.js?v=dev";
import * as kept from "./local-models.js?v=dev";
import { getSettings } from "./settings.js?v=dev";

// Stops what runs now.
let stop = null;
export const stopHere = () => stop?.();

async function modelFile(type, name, describe) {
  const found = await kept.localModel(name);
  if (found && found.type !== type) throw new Error(`"${name}" is a ${found.type} model. Choose another name.`);
  if (found) return found.file;
  const { precision, ...model } = await describe();
  const made = new Blob([await newModelFile(name, model, precision)]);
  await kept.keepModel(made, () => false);
  return made;
}

// Runs to the end. `tell(message)` says what happens, `step(report)` follows the
// training. Resolves with how it ended, "completed" or "cancelled".
export async function trainHere({ type, name, describe, epochs, learningRate, checkpointEvery, tell, step, stopped }) {
  const fft = type === "spectral" ? getSettings().fftSize : 0;
  tell("Checking the recordings…");
  const data = await browserData(fft);
  const model = await modelFile(type, name, describe);
  const job = {
    model: await model.arrayBuffer(),
    ids: data.map((entry) => entry.id),
    files: await Promise.all(data.map((entry) => entry.data.arrayBuffer())),
    validation: data.map((entry) => (entry.held ? 1 : 0)),
    fft, epochs, learningRate, checkpointEvery,
  };
  if (stopped()) return "cancelled";
  tell(`Training ${name} in this browser. Keep this page open.`);
  // Checkpoints are kept one after the other, the newest last.
  let keeping = Promise.resolve();
  let problem = "";
  const ending = await new Promise((resolve, reject) => {
    stop = browserTrain(job, (report, file) => {
      if (file) {
        keeping = keeping.then(async () => {
          ({ problem = "" } = await kept.keepModel(new Blob([file]), () => true));
        });
      }
      step(report);
    }, (error, wasStopped) => {
      stop = null;
      if (error) reject(new Error(error));
      else resolve(wasStopped ? "cancelled" : "completed");
    });
  });
  await keeping;
  if (problem) throw new Error(`Trained, but the browser could not store the model (${problem}). It is held until the page is closed: save it under Libraries → Models.`);
  return ending;
}
