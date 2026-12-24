// The models on the server and the published models.
import { blobRequest, request, save } from "./http.js?v=dev";
import { $, button, element, emit, on, status } from "./ui.js?v=dev";

// Written at deploy from the repository's models folder.
const DEFAULT_LIBRARY = "./models/index.json";

const connected = () => !!sessionStorage.getItem("backendUrl");
const fail = (error) => status("libraryStatus", error.message, true);

// Saving, loading, copying and deleting are the same for every model; its type
// is only shown.
const path = (model) => `/models/${encodeURIComponent(model.model_id)}`;
const typeName = (type) => window.Trainers.list.find((trainer) => trainer.id === type)?.name ?? type;
const isName = (name) => /^[A-Za-z0-9_-]{1,96}$/.test(name);

async function exportModel(model) {
  save(await blobRequest(`${path(model)}/file`), `${model.model_id}.safetensors`);
}

async function copyModel(model) {
  const name = prompt("Name of the copy:", `${model.model_id}-copy`)?.trim();
  if (!name) return;
  if (!isName(name)) throw new Error("A name may hold letters, digits, - and _.");
  await request(`${path(model)}/copy`, { method: "POST", json: { model_id: name } });
  emit("modelschanged");
}

async function deleteModel(model) {
  if (!confirm(`Delete the model "${model.model_id}" from the server?`)) return;
  await request(path(model), { method: "DELETE" });
  emit("modelschanged");
}

function upload(body) {
  return request("/models", { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body });
}

function row(model) {
  const training = model.training || {};
  const details = [
    typeName(model.type),
    model.trained ? "trained" : "untrained",
    `${Number(model.parameter_count).toLocaleString()} parameters`,
    training.sample_rate ? `${training.sample_rate} Hz` : "",
    training.layers ? `${training.layers} layers` : "",
    training.hidden_size ? `width ${training.hidden_size}` : "",
  ].filter(Boolean).join(" · ");
  const action = (label, run, className) => button(label, async () => {
    try {
      await run(model);
    } catch (error) { fail(error); }
  }, className);
  return element("div", { className: "button-row model-row" }, [
    element("div", {}, [
      element("strong", { textContent: model.model_id }),
      element("div", { className: "small-muted", textContent: details }),
    ]),
    element("div", { className: "row-actions" }, [
      action("Export", exportModel, "btn-outline-custom"),
      action("Copy", copyModel),
      action("Delete", deleteModel, "btn-danger-quiet"),
    ]),
  ]);
}

async function refresh() {
  if (!connected()) return status("libraryStatus", "Connect a server in Settings first.");
  try {
    const all = await request("/models");
    emit("modelsloaded", all);
    $("modelLibraryList").replaceChildren(...all.map(row));
    status("libraryStatus", all.length
      ? `${all.length} model(s).`
      : "No models stored yet. Train a model or import a model file.");
  } catch (error) { fail(error); }
}

$("libraryModelFile").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    status("libraryStatus", `Importing ${file.name}…`);
    const { model_id: name } = await upload(file);
    emit("modelschanged");
    status("libraryStatus", `Imported ${name}.`);
  } catch (error) { fail(error); }
  event.target.value = "";
});

// The published library: an index file that lists models and their parts.

let published = null;

async function fetchChecked(url) {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
  return response;
}

async function sha256Hex(blob) {
  const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

async function download(entry) {
  const chunks = [];
  for (const [index, part] of entry.parts.entries()) {
    status("publishedStatus", `Downloading ${entry.name}: part ${index + 1}/${entry.parts.length}…`);
    const url = new URL(part, published.url);
    if (url.protocol !== "https:" && url.origin !== location.origin) throw new Error("Library files must use HTTPS.");
    chunks.push(await (await fetchChecked(url)).blob());
  }
  const model = new Blob(chunks, { type: "application/octet-stream" });
  if (await sha256Hex(model) !== String(entry.sha256).toLowerCase()) {
    throw new Error("The downloaded file does not match the library's SHA-256.");
  }
  return model;
}

function publishedRow(entry) {
  const report = (action) => async () => {
    try {
      await action();
    } catch (error) {
      status("publishedStatus", error.message, true);
    }
  };
  return element("div", { className: "button-row model-row" }, [
    element("strong", { textContent: `${entry.name} · ${(Number(entry.bytes) / 1048576).toFixed(1)} MiB` }),
    button("Load onto server", report(async () => {
      const model = await download(entry);
      status("publishedStatus", `Uploading ${entry.name} to the server…`);
      await upload(model);
      emit("modelschanged");
      status("publishedStatus", `${entry.name} is on the server.`);
    }), "btn-outline-custom"),
    button("Download to computer", report(async () => {
      save(await download(entry), `${entry.id}.safetensors`);
      status("publishedStatus", `Downloaded ${entry.name}.`);
    })),
  ]);
}

function showPublished() {
  if (!published) return;
  const { models } = published;
  $("publishedList").replaceChildren(...models.map(publishedRow));
  status("publishedStatus", models.length
    ? `${models.length} published model(s) from ${published.url}`
    : `${published.url} has no models.`);
}

async function loadPublished() {
  try {
    const url = new URL(localStorage.getItem("modelLibraryUrl") || DEFAULT_LIBRARY, location.href);
    const index = await (await fetchChecked(url)).json();
    const models = (index.models || []).filter((entry) =>
      isName(entry.id) && Array.isArray(entry.parts) && entry.parts.length);
    published = { url, models };
    showPublished();
  } catch (error) {
    published = null;
    $("publishedList").replaceChildren();
    status("publishedStatus", `Could not load the library: ${error.message}`, true);
  }
}

on("connected", refresh);
on("modelschanged", refresh);
on("librarychanged", loadPublished);
// Generate and the dashboard list the selected trainer's models.
on("trainerchange", () => {
  if (connected()) refresh();
});
on("viewshown", (view) => {
  if (view === "models") loadPublished();
  if (view !== "settings" && connected()) refresh();
});
