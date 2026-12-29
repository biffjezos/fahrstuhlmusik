// Training manifests: those kept in this browser, those on each server, and the
// one Train works with.
import { connectedTo, request, save } from "./http.js?v=dev";
import { chosenServer, list, nameOf } from "./servers.js?v=dev";
import { dropManifest, keepManifest, manifestOf, processedRecordings, savedManifests } from "./datasets.js?v=dev";
import { $, button, element, emptyState, on, status } from "./ui.js?v=dev";

const say = (message, bad) => status("manifestStatus", message, bad);
const TRAIN = "trainData";

const length = (milliseconds) => `${Math.round(milliseconds / 60000)} min`;
const described = (count, milliseconds) => `${count} recording(s) · ${length(milliseconds)}`;

// What the page needs of a manifest to work with it; the server checks the rest.
function checked(manifest) {
  if (!manifest?.dataset_id || !Array.isArray(manifest.items) || !manifest.items.length
    || manifest.items.some((item) => !item.item_id || !item.audio_sha256 || !(item.duration_ms > 0))) {
    throw new Error("This is not a training manifest.");
  }
  return manifest;
}

function toTrain(value) {
  localStorage.setItem(TRAIN, value);
  showTrainData();
  location.hash = "#train";
}

function row(title, detail, actions) {
  return element("div", { className: "button-row model-row" }, [
    element("div", {}, [
      element("strong", { textContent: title }),
      element("div", { className: "small-muted", textContent: detail }),
    ]),
    element("div", { className: "row-actions" }, actions),
  ]);
}

const download = (manifest, name) => save(new Blob([JSON.stringify(manifest, null, 2)], { type: "application/json" }),
  `${name.replace(/[^a-zA-Z0-9_-]+/g, "-")}.json`);

let edited = "";
let editingManifest = null;

function edit(name, manifest) {
  edited = name;
  editingManifest = structuredClone(manifest);
  const fields = $("manifestFields");
  const controls = [];
  const addField = (label, value, update, type = "text") => {
    const input = element("input", { type, className: "form-control dark-input", value: value ?? "" });
    input.addEventListener("change", () => update(input.value));
    controls.push(element("div", {}, [
      element("label", { className: "field-label", textContent: label }),
      input,
    ]));
  };
  addField("Description", editingManifest.description || name, (value) => { editingManifest.description = value; });
  editingManifest.items.forEach((item, index) => {
    const heading = element("div", { className: "manifest-entry-title", textContent: item.metadata?.title || item.metadata?.filename || `Recording ${index + 1}` });
    controls.push(heading);
    const split = element("select", { className: "form-select dark-input" }, [
      new Option("Train", "train"), new Option("Validation", "validation"), new Option("Test", "test"),
    ]);
    split.value = item.split || "train";
    split.addEventListener("change", () => { item.split = split.value; });
    controls.push(element("div", {}, [element("label", { className: "field-label", textContent: "Split" }), split]));
    addField("Rights / license basis", item.rights_basis || "", (value) => { item.rights_basis = value; });
    for (const key of ["artist", "title", "album", "genre"]) {
      if (item.metadata && Object.prototype.hasOwnProperty.call(item.metadata, key)) {
        addField(key[0].toUpperCase() + key.slice(1), item.metadata[key], (value) => { item.metadata[key] = value; });
      }
    }
  });
  fields.replaceChildren(...controls);
  $("manifestEdit").hidden = false;
  fields.querySelector("input")?.focus();
}

function closeEdit() {
  edited = "";
  editingManifest = null;
  $("manifestEdit").hidden = true;
}

function showLocal() {
  const all = savedManifests();
  $("localManifests").replaceChildren(...all.map(({ name, manifest }) => row(
    name,
    described(manifest.items.length, manifest.items.reduce((sum, item) => sum + item.duration_ms, 0)),
    [
      button("Copy to Train", () => toTrain(`saved:${name}`)),
      button("Edit", () => edit(name, manifest)),
      button("Save to file", () => download(manifest, name), "btn-outline-custom"),
      button("Delete", () => {
        if (!confirm(`Delete the manifest “${name}” from this browser?`)) return;
        if (edited === name) closeEdit();
        dropManifest(name);
      }, "btn-danger-quiet"),
    ],
  )));
  if (!all.length) $("localManifests").replaceChildren(emptyState("No manifest kept here yet."));
}

const connected = () => list().filter((server) => connectedTo(server.id));

// Only the newest listing is shown.
let asked = 0;

async function showServers() {
  const question = ++asked;
  const panels = connected().map((server) => {
    const id = `manifestsOn-${server.id}`;
    const line = element("div", { id, className: "inline-status", role: "status", textContent: "Asking the server…" });
    const found = element("div", { className: "model-list" });
    const node = element("details", { className: "panel mt-3 server-collection-card" }, [
      element("summary", { className: "panel-kicker", textContent: `ON ${nameOf(server).toUpperCase()}` }),
      line,
      found,
    ]);
    return { server, id, node, found };
  });
  $("serverManifests").replaceChildren(...(panels.length ? panels.map((panel) => panel.node) : [element("details", { className: "panel server-collection-card" }, [element("summary", { className: "panel-kicker", textContent: "ON THE SERVER(S)" }), emptyState("Connect a server to see its manifests here.")])]));
  await Promise.all(panels.map(async ({ server, id, found }) => {
    const tell = (message, bad) => status(id, message, bad);
    const dataset = (entry) => `/datasets/${encodeURIComponent(entry.dataset_id)}`;
    const fetched = (entry) => request(dataset(entry), { server: server.id });
    const attempt = (work) => async () => {
      try {
        await work();
      } catch (error) {
        tell(error.message, true);
      }
    };
    try {
      const all = await request("/datasets", { server: server.id });
      if (question !== asked) return;
      found.replaceChildren(...all.map((entry) => row(
        entry.description || entry.dataset_id,
        `${described(entry.item_count, entry.duration_ms)} · ${entry.description || "Training manifest"}`,
        [
          // Train uses the manifests of its own server.
          ...(chosenServer("train")?.id === server.id ? [button("Copy to Train", () => toTrain(`server:${entry.dataset_id}`))] : []),
          button("Copy to browser", attempt(async () => {
            tell(`Downloading ${entry.dataset_id}…`);
            keepManifest(entry.dataset_id, await fetched(entry));
            tell(`${entry.dataset_id} is in this browser.`);
          })),
          button("Save to file", attempt(async () => download(await fetched(entry), entry.dataset_id)), "btn-outline-custom"),
          button("Delete", attempt(async () => {
            if (!confirm(`Delete "${entry.dataset_id}" from ${nameOf(server)}, with every recording only it holds there? Trained models and this browser are kept.`)) return;
            tell(`Deleting ${entry.dataset_id}…`);
            await request(dataset(entry), { server: server.id, method: "DELETE" });
            await showServers();
          }), "btn-danger-quiet"),
        ],
      )));
      if (!all.length) found.replaceChildren(emptyState("No manifests kept on this server yet."));
      tell(all.length ? `${all.length} manifest(s).` : "No manifests on this server.");
    } catch (error) {
      tell(error.status === 404 || error.status === 405 ? "This server is an earlier build and cannot list its manifests." : error.message, true);
    }
  }));
}

// The recordings a new manifest can be made of: those of every library ticked.
// What the person unticked stays unticked while the lists are redrawn.
let libraries = [];
const leftLibraries = new Set();
const leftRecordings = new Set();

function tick(text, set, key, changed = () => {}) {
  const box = element("input", { type: "checkbox", checked: !set.has(key) });
  box.addEventListener("change", () => {
    if (box.checked) set.delete(key);
    else set.add(key);
    changed();
  });
  return element("label", { className: "check-line" }, [box, ` ${text}`]);
}

const ticked = () => libraries.filter((entry) => !leftLibraries.has(entry.library));
const chosenRecordings = () => ticked().flatMap((entry) => entry.recordings.map(({ item }) => item))
  .filter((item) => !leftRecordings.has(item));

function showPick() {
  const rows = ticked().flatMap((entry) => entry.recordings.map(({ item, name }) => tick(`${name} · ${entry.library}`, leftRecordings, item)));
  $("manifestPick").replaceChildren(...rows);
  if (!rows.length) {
    $("manifestPick").replaceChildren(element("div", { className: "small-muted", textContent: "No processed recordings in the ticked libraries." }));
  }
}

async function showSources() {
  libraries = await processedRecordings();
  $("manifestSources").replaceChildren(...libraries.map(({ library, total, recordings }) => tick(
    `${library} (${recordings.length} of ${total} processed)`, leftLibraries, library, showPick)));
  showPick();
}

// What Train can learn from: the recording library shown, or a manifest.
let trainAsked = 0;

async function showTrainData() {
  const question = ++trainAsked;
  const server = chosenServer("train");
  let remote = [];
  let problem = "";
  if (server && connectedTo(server.id)) {
    remote = await request("/datasets", { server: server.id }).catch((error) => {
      problem = `Cannot list the server's manifests: ${error.message}`;
      return [];
    });
  }
  if (question !== trainAsked) return;
  const picked = localStorage.getItem(TRAIN) || "";
  const options = [
    new Option("The recording library shown under Recordings", ""),
    ...savedManifests().map(({ name }) => new Option(`Manifest: ${name}`, `saved:${name}`)),
    ...remote.map((entry) => new Option(`On the server: ${entry.description || "Training manifest"} (${entry.item_count})`, `server:${entry.dataset_id}`)),
  ];
  // A choice that cannot be seen now stays chosen: it is not replaced silently.
  if (picked && !options.some((option) => option.value === picked)) options.push(new Option(`${picked.replace(/^\w+:/, "")} (not found)`, picked));
  $("trainData").replaceChildren(...options);
  $("trainData").value = picked;
  $("trainRecordings").hidden = !!picked;
  status("trainDataStatus", problem, !!problem);
}

$("trainData").addEventListener("change", () => {
  localStorage.setItem(TRAIN, $("trainData").value);
  showTrainData();
});

$("newManifest").addEventListener("click", () => {
  $("manifestCreateForm").hidden = false;
  $("manifestName").focus();
  showSources();
});
$("cancelManifest").addEventListener("click", () => {
  $("manifestCreateForm").hidden = true;
  $("manifestName").value = "";
});
$("createManifest").addEventListener("click", async () => {
  try {
    const name = $("manifestName").value.trim();
    if (!name) throw new Error("Enter a name for the manifest.");
    if (savedManifests().some((entry) => entry.name === name)) throw new Error(`There is a manifest “${name}” already.`);
    const chosen = chosenRecordings();
    if (!chosen.length) throw new Error("Choose at least one processed recording.");
    if (!$("manifestRights").checked) throw new Error("Confirm that you have permission to train on these recordings.");
    const manifest = await manifestOf(chosen);
    manifest.description = name;
    keepManifest(name, manifest);
    $("manifestName").value = "";
    say(`Created “${name}” with ${manifest.items.length} recording(s).`);
    $("manifestCreateForm").hidden = true;
  } catch (error) {
    say(error.message, true);
  }
});

$("loadManifest").addEventListener("click", () => $("loadManifestFile").click());
$("loadManifestFile").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (!file) return;
  try {
    const manifest = checked(JSON.parse(await file.text()));
    const name = file.name.replace(/\.json$/i, "");
    manifest.description = name;
    if (savedManifests().some((entry) => entry.name === name) && !confirm(`Replace the manifest “${name}” in this browser?`)) return;
    keepManifest(name, manifest);
    say(`Loaded “${name}”.`);
  } catch (error) {
    say(`Could not load ${file.name}: ${error.message}`, true);
  }
});

$("saveManifest").addEventListener("click", () => {
  try {
    if (!editingManifest) throw new Error("No manifest is open for editing.");
    keepManifest(edited, checked(editingManifest));
    say(`Saved “${edited}”.`);
    closeEdit();
  } catch (error) {
    say(error.message, true);
  }
});
$("closeManifest").addEventListener("click", closeEdit);

const visible = (id) => !$(id).closest("[data-view]").hidden;
function show() {
  if (visible("serverManifests")) {
    showLocal();
    showSources();
    showServers();
  }
  if (visible("trainData")) showTrainData();
}
on("viewshown", show);
on("connected", show);
on("serverschanged", show);
on("manifestschanged", () => {
  showLocal();
});
on("datasetschanged", () => {
  if (visible("serverManifests")) showSources();
});
document.querySelector('[data-show-library="manifests"]').addEventListener("click", show);
show();
