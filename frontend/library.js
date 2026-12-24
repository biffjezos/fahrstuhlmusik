// The models on the server and the published models.
import { blobRequest, request, save } from "./http.js?v=dev";
import { $, button, element, emit, fill, on, status } from "./ui.js?v=dev";

// Written at deploy from the repository's models folder.
const DEFAULT_LIBRARY = "./models/index.json";

const connected = () => !!sessionStorage.getItem("backendUrl");
const fail = (error) => status("libraryStatus", error.message, true);

function created(model) {
  if (!model.created_at) return "";
  const value = Number(model.created_at);
  return `created ${new Date(Number.isFinite(value) ? value * 1000 : model.created_at).toLocaleDateString()}`;
}

function row(model) {
  const training = model.training || {};
  const details = [
    model.model_id,
    model.trained ? "trained" : "untrained",
    created(model),
    training.sample_rate ? `${training.sample_rate} Hz` : "",
    training.codec_id,
    training.architecture_id,
    training.layers ? `${training.layers} layers` : "",
    training.hidden_size ? `width ${training.hidden_size}` : "",
    model.parameter_count ? `${Number(model.parameter_count).toLocaleString()} parameters` : "",
  ].filter(Boolean).join(" · ");
  const actions = [];
  if (model.type === "transformer") {
    actions.push(button("Export Safetensors", async () => {
      try {
        save(await blobRequest(`/models/${encodeURIComponent(model.model_id)}/download`), `${model.model_id}.safetensors`);
      } catch (error) { fail(error); }
    }));
  }
  return element("div", { className: "button-row model-row" }, [
    element("div", {}, [
      element("strong", { textContent: model.name }),
      element("div", { className: "small-muted", textContent: details }),
    ]),
    ...actions,
  ]);
}

async function refresh() {
  if (!connected()) return status("libraryStatus", "Connect a server in Settings first.");
  try {
    const all = await request("/models");
    emit("modelsloaded", all);
    const trainer = window.Trainers.selected();
    const models = all.filter((model) => model.type === trainer.id);
    const spectral = all.filter((model) => model.type === "spectral");
    const option = (model) => new Option(`${model.name} · ${model.model_id}`, model.model_id);
    fill($("trainingModelSelect"), [new Option("The active model", ""), ...spectral.filter((model) => !model.active).map(option)]);
    const trained = spectral.filter((model) => model.trained).map(option);
    fill($("trainedModelSelect"), trained.length ? trained : [new Option("Train a model first", "")]);
    $("modelLibraryList").replaceChildren(...models.map(row));
    status("libraryStatus", models.length
      ? `${models.length} ${trainer.name} model(s).`
      : "No models stored yet. Train a model or import a model file.");
  } catch (error) { fail(error); }
}

$("saveModelSnapshot").addEventListener("click", async () => {
  const name = $("snapshotModelName").value.trim();
  if (!name) return status("libraryStatus", "Enter a name for this copy.", true);
  try {
    const result = await request("/models/snapshot", { method: "POST", json: { model_id: crypto.randomUUID(), name } });
    $("snapshotModelName").value = "";
    await refresh();
    status("libraryStatus", `Saved ${result.name} as a separate model. The active model was not changed.`);
  } catch (error) { fail(error); }
});

$("libraryModelFile").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    status("libraryStatus", `Importing ${file.name}…`);
    const result = await request("/models", { method: "POST", headers: { "Content-Type": "application/json" }, body: file });
    await refresh();
    status("libraryStatus", `Imported model ${result.model_id}.`);
  } catch (error) { fail(error); }
  event.target.value = "";
});

$("saveModel").addEventListener("click", async () => {
  try {
    const artifact = await request("/model/artifact");
    save(new Blob([JSON.stringify(artifact, null, 2)], { type: "application/json" }), "spectral-model.json");
    status("libraryStatus", "Exported the active model to spectral-model.json.");
  } catch (error) { fail(error); }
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

function publishedRow(entry, trainer) {
  const file = `${entry.id}.${trainer === "transformer" ? "safetensors" : "json"}`;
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
      await request(trainer === "transformer" ? `/models/transformer/import/${encodeURIComponent(entry.id)}` : "/models",
        { method: "POST", headers: { "Content-Type": trainer === "transformer" ? "application/octet-stream" : "application/json" }, body: model });
      status("publishedStatus", `${entry.name} is on the server.`);
      await refresh();
    }), "btn-outline-custom"),
    button("Download to computer", report(async () => {
      save(await download(entry), file);
      status("publishedStatus", `Downloaded ${entry.name}.`);
    })),
  ]);
}

function showPublished() {
  if (!published) return;
  const trainer = window.Trainers.selected().id;
  const models = published.models.filter((entry) => entry.trainer === trainer);
  $("publishedList").replaceChildren(...models.map((entry) => publishedRow(entry, trainer)));
  status("publishedStatus", models.length
    ? `${models.length} published model(s) from ${published.url}`
    : `${published.url} has no models for this trainer.`);
}

async function loadPublished() {
  try {
    const url = new URL(localStorage.getItem("modelLibraryUrl") || DEFAULT_LIBRARY, location.href);
    const index = await (await fetchChecked(url)).json();
    const models = (index.models || []).filter((entry) =>
      /^[A-Za-z0-9_-]{1,96}$/.test(entry.id) && Array.isArray(entry.parts) && entry.parts.length);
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
on("trainerchange", () => {
  showPublished();
  if (connected()) refresh();
});
on("viewshown", (view) => {
  if (view === "models") loadPublished();
  if (view !== "settings" && connected()) refresh();
});
