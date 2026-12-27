// The model files this browser keeps: loaded without a server, used here, and
// sent to a server when it is to work with one.
import { describeModel } from "./browser-song.js?v=dev";
import { request } from "./http.js?v=dev";
import { emit } from "./ui.js?v=dev";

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

// Each with what a server would list of it, and its `file`.
export const localModels = () => transact("readonly", (store) => store.getAll());

export const localModel = (name) => transact("readonly", (store) => store.get(name));

// Keep a model file under the name it carries; a kept one of that name is
// replaced only if `replace` says so.
export async function keepModel(file, replace) {
  const info = await describeModel(file);
  if (await localModel(info.model_id) && !await replace(info.model_id)) return null;
  await transact("readwrite", (store) => store.put({ ...info, file: new Blob([file]) }));
  emit("localmodelschanged");
  return info.model_id;
}

export async function dropModel(name) {
  await transact("readwrite", (store) => store.delete(name));
  emit("localmodelschanged");
}

// Before `server` works with the model `name`: one only this browser has is
// sent to it.
export async function onServer(name, server) {
  const known = await request("/models", { server });
  if (known.some((model) => model.model_id === name)) return;
  const kept = await localModel(name);
  if (!kept) return;
  await request("/models", { server, method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: kept.file });
  emit("modelschanged");
}
