// The models on the server and the published models.
import { connectedTo, modelBlob, request, save } from "./http.js?v=dev";
import { chosenServer, list, nameOf } from "./servers.js?v=dev";
import { sha256Hex } from "./digest.js?v=dev";
import { dropModel, keepModel, localModels, newModelSpec } from "./local-models.js?v=dev";
import { newModelFile } from "./browser-song.js?v=dev";
import { browserPrecision, fastest } from "./places.js?v=dev";
import { $, button, element, emit, invalid, on, status } from "./ui.js?v=dev";

// The server whose models are listed: the one picked here, else the one that
// trains.
let picked = "";
const shown = () => [picked, chosenServer("train")?.id, chosenServer("generate")?.id, list()[0]?.id]
  .find((id) => list().some((server) => server.id === id)) || "";
const others = () => list().filter((server) => server.id !== shown() && connectedTo(server.id));
const connected = () => !!shown() && !!connectedTo(shown());

function showServers() {
  const select = $("libraryServer");
  select.replaceChildren(...list().map((server) => new Option(nameOf(server), server.id)));
  select.value = shown();
  $("libraryServerChoice").hidden = list().length < 2;
}
const api = (path, options) => request(path, { server: shown(), ...options });
const fail = (error) => status("libraryStatus", error.message, true);

// What was just done; the list reloaded after it shows this instead of a count.
let note = "";
function changed(message) {
  note = message;
  emit("modelschanged");
}

// Saving, loading, copying and deleting are the same for every model; its type
// is only shown.
const path = (model) => `/models/${encodeURIComponent(model.model_id)}`;
const typeName = (type) => window.Trainers.list.find((trainer) => trainer.id === type)?.name ?? type;

const modelFile = (model) => modelBlob(model.model_id, { server: shown() });

async function exportModel(model) {
  save(await modelFile(model), `${model.model_id}.safetensors`);
}

// Through the browser, so that the servers need not reach each other.
async function sendModel(model, to) {
  status("libraryStatus", `Sending ${model.model_id} to ${nameOf(to)}…`);
  await upload(await modelFile(model), to.id);
  changed(`${model.model_id} is on ${nameOf(to)}.`);
}

// Train is filled with this model, its name and size, and opened.
function fillTrain(model) {
  const change = (id, value) => {
    $(id).value = value;
    $(id).dispatchEvent(new Event("change"));
  };
  const { fields } = window.Trainers.list.find((trainer) => trainer.id === model.type);
  const values = Object.entries(fields(model));
  // One kept by an earlier build says less of itself: nothing is changed then.
  if (values.some(([, value]) => value === undefined)) {
    throw new Error(`${model.model_id} has no sizes to copy. Load its file again.`);
  }
  change("trainerChoice", model.type);
  for (const [id, value] of values) change(id, value);
  location.hash = "#train";
}

async function duplicateModel(model) {
  const name = prompt("Name of the copy:", `${model.model_id}-copy`)?.trim();
  if (!name) return;
  await api(`${path(model)}/copy`, { method: "POST", json: { model_id: name } });
  changed(`Duplicated as ${name}.`);
}

async function deleteModel(model) {
  if (!confirm(`Delete the model "${model.model_id}" from the server?`)) return;
  await api(`/v1/artifacts/${encodeURIComponent(model.model_id)}`, { method: "DELETE" });
  changed(`Deleted ${model.model_id}.`);
}

function upload(body, server = shown()) {
  return api("/models", { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body, server });
}

// A server's list says the size of its file; here the file is at hand.
const fileSize = (bytes) => (bytes ? `${(bytes / 1e6).toFixed(1)} MB` : "");

function details(model) {
  const training = model.training || {};
  return [
    typeName(model.type),
    model.trained ? "trained" : "untrained",
    `${Number(model.parameter_count).toLocaleString()} parameters`,
    training.sample_rate ? `${training.sample_rate} Hz` : "",
    training.layers ? `${training.layers} layers` : "",
    training.hidden_size ? `width ${training.hidden_size}` : "",
    fileSize(model.file?.size ?? model.file_bytes),
  ].filter(Boolean).join(" · ");
}

function row(model) {
  const action = (label, run, className) => button(label, async () => {
    try {
      await run(model);
    } catch (error) { fail(error); }
  }, className);
  return element("div", { className: "col-12 row g-2 align-items-center model-row" }, [
    element("div", { className: "col-12 col-lg-4" }, [
      element("strong", { textContent: model.model_id }),
      element("div", { className: "small-muted", textContent: details(model) }),
    ]),
    element("div", { className: "col-12 col-lg-8 row-actions d-flex flex-wrap gap-2" }, [
      action("Export", exportModel, "btn-outline-custom"),
      action("Copy to Train", fillTrain),
      action("Duplicate", duplicateModel),
      ...others().map((server) => action(`Send to ${nameOf(server)}`, () => sendModel(model, server))),
      action("Delete", deleteModel, "btn-danger-quiet"),
    ]),
  ]);
}

async function refresh() {
  showServers();
  if (!connected()) return status("libraryStatus", "Connect a server in Settings first.");
  try {
    const server = shown();
    const all = await api("/models");
    if (server !== shown()) return;
    // The dashboard counts the training server's models.
    if (server === chosenServer("train")?.id) emit("modelsloaded", all);
    $("modelLibraryList").replaceChildren(...all.map(row));
    status("libraryStatus", note || (all.length
      ? `${all.length} model(s) · ${all.reduce((sum, model) => sum + Number(model.parameter_count), 0).toLocaleString()} parameters in all.`
      : "No models stored yet. Train a model or import a model file."));
    note = "";
  } catch (error) { fail(error); }
}

// The settings of a new model are folded away until New model opens them; the
// button then saves, and they fold away again once the model is made.
function fold(open) {
  $("newModelSettings").hidden = !open;
  $("newModel").textContent = open ? "Save" : "New model";
}

// An untrained model, made on the listed server with the fastest it has; in
// this browser if there is none, or it does not say what it has.
async function newModel() {
  const field = $("newModelName");
  field.value = field.value.trim();
  invalid(field, field.checkValidity() ? "" : field.validationMessage);
  if (!field.checkValidity()) return;
  const name = field.value;
  const say = (message, bad) => status("newModelStatus", message, bad);
  const spec = newModelSpec(window.Trainers.selected().id);
  const server = shown();
  const device = connected() ? fastest(server) : null;
  if (device) {
    say(`Creating ${name} on the server…`);
    await api("/models/initialize", { server, method: "POST", json: { model_id: name, ...spec, ...device } });
    emit("modelschanged");
    fold(false);
    return say(`Created ${name} on the server.`);
  }
  say(`Creating ${name} in this browser…`);
  const made = await newModelFile(name, spec, await browserPrecision());
  const { name: kept, problem } = await keepModel(new Blob([made]), () => false);
  if (!kept) return say(`This browser already has a model ${name}.`, true);
  fold(false);
  say(problem ? `Created ${name} until this page is closed; the browser could not store it: ${problem}` : `Created ${name} in this browser.`, !!problem);
}
$("newModel").addEventListener("click", async () => {
  if ($("newModelSettings").hidden) {
    status("newModelStatus", "");
    $("newModelName").value = "";
    fold(true);
    return $("newModelName").focus();
  }
  $("newModel").disabled = true;
  try {
    await newModel();
  } catch (error) {
    status("newModelStatus", error.message, true);
  }
  $("newModel").disabled = false;
});

// Loading keeps the file in this browser; a connected server gets it too.
$("loadModel").addEventListener("click", () => $("libraryModelFile").click());
$("libraryModelFile").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  const say = (message, bad) => status("newModelStatus", message, bad);
  try {
    say(`Loading ${file.name}…`);
    const { name, problem } = await keepModel(file, (kept) => confirm(`Replace the model "${kept}" kept in this browser?`));
    if (!name) return say("Kept the earlier one.");
    say(problem ? `Loaded ${name} until this page is closed; the browser could not store it: ${problem}` : `Loaded ${name}.`, !!problem);
  } catch (error) {
    say(error.message, true);
  }
  // A connected server gets the file even if the browser could not take it.
  if (!connected()) return;
  try {
    const { model_id: name } = await upload(file);
    changed(`Imported ${name}.`);
  } catch (error) { fail(error); }
});

function localRow(model) {
  const action = (label, run, className) => button(label, async () => {
    try {
      await run();
    } catch (error) { status("localModelStatus", error.message, true); }
  }, className);
  return element("div", { className: "col-12 row g-2 align-items-center model-row" }, [
    element("div", { className: "col-12 col-lg-4" }, [
      element("strong", { textContent: model.model_id }),
      element("div", { className: "small-muted", textContent: details(model) }),
    ]),
    element("div", { className: "col-12 col-lg-8 row-actions d-flex flex-wrap gap-2" }, [
      action("Export", () => save(model.file, `${model.model_id}.safetensors`), "btn-outline-custom"),
      action("Copy to Train", () => fillTrain(model)),
      action("Delete", async () => {
        if (confirm(`Delete the model "${model.model_id}" from this browser?`)) await dropModel(model.model_id);
      }, "btn-danger-quiet"),
    ]),
  ]);
}

async function showLocal() {
  const kept = await localModels();
  $("localModelList").replaceChildren(...kept.map(localRow));
  status("localModelStatus", kept.length ? "" : "No models kept here yet.");
}

// The published library: an index file that lists models and their parts.

let published = null;

async function fetchChecked(url) {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
  return response;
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
  return element("div", { className: "col-12 row g-2 align-items-center model-row" }, [
    element("div", { className: "col-12 col-lg-4" }, [
      element("strong", { textContent: `${entry.name} · ${(Number(entry.bytes) / 1048576).toFixed(1)} MiB` }),
    ]),
    element("div", { className: "col-12 col-lg-8 d-flex flex-wrap gap-2" }, [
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
    ]),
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

// The index, or why this address is not one.
async function readIndex(url) {
  const hint = "Use the address of the index.json file itself; on GitHub Pages it is https://OWNER.github.io/REPOSITORY/models/index.json.";
  if (url.hostname === "github.com") throw new Error(`This is a GitHub web page, which a browser may not read. ${hint}`);
  let response;
  try {
    response = await fetchChecked(url);
  } catch (error) {
    if (!(error instanceof TypeError)) throw error;
    throw new Error(`The address cannot be reached or does not allow this page to read it. ${hint}`);
  }
  const index = await response.json().catch(() => null);
  if (!Array.isArray(index?.models)) throw new Error(`This is not a library index. ${hint}`);
  return index;
}

async function loadPublished() {
  const address = localStorage.getItem("modelLibraryUrl");
  if (!address) {
    published = null;
    $("publishedList").replaceChildren();
    return status("publishedStatus", "Enter a library address in Settings.");
  }
  try {
    const url = new URL(address, location.href);
    const index = await readIndex(url);
    const models = index.models.filter((entry) =>
      typeof entry.id === "string" && Array.isArray(entry.parts) && entry.parts.length);
    published = { url, models };
    showPublished();
  } catch (error) {
    published = null;
    $("publishedList").replaceChildren();
    status("publishedStatus", `Could not load the library: ${error.message}`, true);
  }
}

on("localmodelschanged", showLocal);
for (const event of ["connected", "serverschanged"]) on(event, showLocal);
on("connected", refresh);
on("generationconnected", refresh);
on("serverschanged", refresh);
$("libraryServer").addEventListener("change", () => {
  picked = $("libraryServer").value;
  refresh();
});
on("modelschanged", refresh);
on("librarychanged", loadPublished);
// Generate and the dashboard list the selected trainer's models.
on("trainerchange", () => {
  if (connected()) refresh();
});
on("viewshown", (view) => {
  if (view === "models") {
    loadPublished();
    showLocal();
  }
  if (view !== "settings" && connected()) refresh();
});
