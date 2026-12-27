// The model files this browser keeps: loaded without a server, used here, and
// sent to a server when it is to work with one.
import { describeModel, newModelFile } from "./browser-song.js?v=dev";
import { connectedTo, modelBlob, request } from "./http.js?v=dev";
import { $, emit, invalid } from "./ui.js?v=dev";
import { chosen } from "./places.js?v=dev";
import { getSettings } from "./settings.js?v=dev";

const DATABASE = "fahrstuhlmusik-models";
const STORE = "models";

// One transaction on the store; gives the result of the request `work` makes.
async function transact(mode, work) {
  const db = await new Promise((resolve, reject) => {
    const open = indexedDB.open(DATABASE, 1);
    open.onupgradeneeded = () => open.result.createObjectStore(STORE, { keyPath: "model_id" });
    open.onerror = () => reject(open.error);
    open.onsuccess = () => resolve(open.result);
  });
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE, mode);
    const asked = work(transaction.objectStore(STORE));
    transaction.oncomplete = () => { db.close(); resolve(asked.result); };
    transaction.onabort = () => { db.close(); reject(transaction.error || new Error("The browser refused to store it.")); };
  });
}

// Those the browser could not store: held until the page is closed.
const unsaved = new Map();

// A record kept as bytes, where the browser would not store the file, as a file.
const opened = (record) => (record?.bytes ? { ...record, file: new Blob([record.bytes]) } : record);
const put = (record) => transact("readwrite", (store) => store.put(record));

// Each with what a server would list of it, and its `file`.
export async function localModels() {
  const stored = await transact("readonly", (store) => store.getAll()).catch(() => []);
  return [...unsaved.values(), ...stored.filter((model) => !unsaved.has(model.model_id)).map(opened)];
}

export const localModel = async (name) => unsaved.get(name)
  ?? opened(await transact("readonly", (store) => store.get(name)).catch(() => undefined));

// Keep a model file under the name it carries; one of that name is replaced
// only if `replace` says so, else nothing is returned. `problem` says why the
// browser could not store it.
export async function keepModel(file, replace) {
  const info = await describeModel(file);
  if (await localModel(info.model_id) && !await replace(info.model_id)) return {};
  const model = { ...info, file: new Blob([file]) };
  let problem;
  try {
    // Some browsers fail to store a file and still store its bytes.
    await put(model).catch(async () => put({ ...info, bytes: await file.arrayBuffer() }));
    unsaved.delete(info.model_id);
  } catch (error) {
    unsaved.set(info.model_id, model);
    problem = [error?.name, error?.message].filter(Boolean).join(": ") || "no storage";
  }
  emit("localmodelschanged");
  return { name: info.model_id, problem };
}

export async function dropModel(name) {
  if (!unsaved.delete(name)) await transact("readwrite", (store) => store.delete(name));
  emit("localmodelschanged");
}

// Before `server` works with the model `name`: one only this browser has is
// sent to it.
export async function onServer(name, server, tell) {
  const known = await request("/models", { server });
  if (known.some((model) => model.model_id === name)) return;
  const kept = await localModel(name);
  if (!kept) return;
  tell?.(`Sending model ${name} to the server (${(kept.file.size / 1e6).toFixed(0)} MB)…`);
  await request("/models", { server, method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: kept.file });
  emit("modelschanged");
}

// What a new model of `type` would be, from the fields of Libraries → Models.
export function newModelSpec(type) {
  if (type === "spectral") {
    const { sampleRate, fftSize } = getSettings();
    return { type, preprocessing: { sample_rate: sampleRate, fft_size: fftSize, hop_size: fftSize / 4 } };
  }
  const { shape } = window.Trainers.list.find((trainer) => trainer.id === type);
  const fields = [...Object.values(shape), "transformerSeed"].map($);
  for (const field of fields) invalid(field, field.checkValidity() ? "" : field.validationMessage);
  if (!fields.every((field) => field.checkValidity())) throw new Error("Correct the model's size under Libraries → Models.");
  return {
    type,
    seed: Number($("transformerSeed").value),
    shape: Object.fromEntries(Object.entries(shape).map(([key, id]) => [key, Number($(id).value)])),
  };
}

// The model `name` of `type`: the one that exists, or a new one as `describe()`
// says, made on the training server if one is connected and else here.
export async function ensureModel(name, type, describe, tell) {
  const connected = connectedTo("train");
  let found;
  if (connected) {
    await onServer(name, "train", tell);
    found = (await request("/models", { server: "train" })).find((model) => model.model_id === name);
  } else {
    found = await localModel(name);
  }
  if (found && found.type !== type) throw new Error(`"${name}" is a ${found.type} model. Choose another name.`);
  const file = () => (connected ? modelBlob(name, { server: "train" }) : found.file);
  if (found) return { created: false, file };
  const { precision, ...model } = { type, ...await describe() };
  if (connected) {
    tell?.(`Making the new model ${name} on the server…`);
    await request("/models/initialize", { server: "train", method: "POST", json: { model_id: name, ...model, ...chosen("train") } });
    emit("modelschanged");
    return { created: true, file };
  }
  const made = new Blob([await newModelFile(name, model, precision)]);
  const { problem } = await keepModel(made, () => false);
  return { created: true, file: () => made, problem };
}
