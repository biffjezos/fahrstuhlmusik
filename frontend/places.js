// For every step its own choice of where it runs and what computes there: this
// browser, or one of the servers, with the backends that machine reports.
import { detect } from "./browser-song.js?v=dev";
import { request } from "./http.js?v=dev";
import { BROWSER, chosenServer, list, nameOf, setWhere, STEPS, tokenOf, where } from "./servers.js?v=dev";
import { element, emit, on, status } from "./ui.js?v=dev";

// Each server's backends as it lists them, by its entry in the list.
const listed = new Map();
// What this browser says it can do; null while it is being asked.
let here = null;

const trainer = () => window.Trainers.selected().id;
// The Spectral model's frames are computed on the processor everywhere.
const frames = (step) => step === "process" && trainer() === "spectral";
// Several CUDA cards can share a Transformer's training, or tokenize a
// recording each. Vulkan's card may be any of them, so it is used alone.
const several = (step) => step !== "generate" && trainer() === "transformer" && backendOf(step) === "cuda";

const browserBackends = (step) => [
  // Training in this browser is for WebGPU only.
  ...(step === "train" ? [] : [{ id: "cpu", name: "CPU" }]),
  ...(frames(step) ? [] : [{ id: "webgpu", name: "WebGPU", missing: here ? here.webgpuUnavailable : "being checked" }]),
];

function backends(step) {
  if (where(step) === BROWSER) return browserBackends(step);
  if (!where(step)) return [];
  if (frames(step)) return [{ id: "cpu", name: "CPU" }];
  return (listed.get(where(step)) || []).map((backend) => ({
    id: backend.backend,
    name: backend.name,
    missing: backend.cards.some((card) => card.usable) ? null : backend.reason || "no usable card",
  }));
}

const usable = (step) => backends(step).filter((backend) => !backend.missing);
const place = (step) => (where(step) === BROWSER ? BROWSER : chosenServer(step)?.url || "");
const backendKey = (step) => `backend.${step}.${trainer()}.${place(step)}`;

// What computes `step`, or "". The only one a machine has needs no choice.
export function backendOf(step) {
  const options = usable(step);
  const stored = localStorage.getItem(backendKey(step));
  if (options.some((backend) => backend.id === stored)) return stored;
  return options.length === 1 ? options[0].id : "";
}

// The cards of the chosen backend of the chosen server.
function cards(step) {
  if (where(step) === BROWSER || frames(step)) return [];
  const backend = (listed.get(where(step)) || []).find((entry) => entry.backend === backendOf(step));
  return (backend?.cards || []).map((card) => ({ ...card, label: `${backend.name} ${card.card}: ${card.name}` }));
}

const cardsKey = (step) => `cards.${backendKey(step)}`;

// A concise description of the configured machine and compute backend.
export function activeBackend(step) {
  const machine = where(step);
  if (!machine || (step === "train" && machine === BROWSER)) return "Not configured";
  const backend = backends(step).find((entry) => entry.id === backendOf(step));
  if (machine === BROWSER) return `This Browser - ${backend?.name || "Backend not selected"}`;
  const server = chosenServer(step);
  const device = chosenCards(step)[0];
  const accelerator = device ? `${device.name} (#${device.card})` : "device not selected";
  return `This Server (${server ? nameOf(server) : "unknown"}) · ${accelerator} - ${backend?.name || backendOf(step) || "Backend not selected"}`;
}

function chosenCards(step) {
  const all = cards(step).filter((card) => card.usable);
  const stored = JSON.parse(localStorage.getItem(cardsKey(step)) || "[]");
  const found = all.filter((card) => stored.includes(card.label));
  const fits = found.length === 1 || several(step);
  if (found.length && found.length === stored.length && fits) return found;
  // A choice that no longer matches is dropped.
  if (stored.length) localStorage.removeItem(cardsKey(step));
  return all.length === 1 ? all : [];
}

// What a request to the step's server names, or null.
export function chosen(step) {
  const found = chosenCards(step);
  return found.length ? { backend: backendOf(step), cards: found.map((card) => card.card) } : null;
}

// True if the step's machine is known and the choice is still to be made.
export function choiceMissing(step) {
  if (where(step) === BROWSER) return !backendOf(step);
  return listed.has(where(step)) && !chosen(step);
}

// The fastest a server offers: CUDA, else Vulkan, else its CPU, on the card
// with the most memory. Null while the server has not said what it has.
export function fastest(server) {
  for (const id of ["cuda", "vulkan", "cpu"]) {
    const found = listed.get(server)?.find((backend) => backend.backend === id);
    const [card] = (found?.cards || []).filter((entry) => entry.usable)
      .sort((a, b) => (b.memory_total_bytes || 0) - (a.memory_total_bytes || 0));
    if (card) return { backend: id, cards: [card.card] };
  }
  return null;
}

// The format of a model made in this browser with no backend chosen.
export async function browserPrecision() {
  here ||= await detect();
  return here.precisions.webgpu || here.precisions.cpu;
}

// The format a new Transformer model is made in where `step` computes, as that
// machine's library says; "" while that is not chosen.
export async function newModelPrecision(step) {
  if (where(step) === BROWSER) {
    here ||= await detect();
    return here.precisions[backendOf(step)] || "";
  }
  const formats = [...new Set(chosenCards(step).map((card) => card.precision))];
  return formats.length === 1 ? formats[0] : "";
}

// What happens when two steps run on one device of one server.
const MEETINGS = [
  ["generate", "train", "Generating on the device that trains pauses training until the song ends or is stopped."],
  ["process", "train", "Tokenizing and training use one device: tokenizing waits while training runs, and training cannot start while it tokenizes."],
  ["process", "generate", "Tokenizing pauses while a song is generated on the same device."],
];
let meetingsAsked = 0;
let meetings = {};

// The server says whether two choices meet; the page only words it.
async function showMeetings() {
  const question = ++meetingsAsked;
  const found = {};
  for (const [one, other, text] of MEETINGS) {
    const [first, second] = [chosen(one), chosen(other)];
    if (!first || !second || chosenServer(one)?.url !== chosenServer(other)?.url) continue;
    let warning = "";
    try {
      const { shared } = await request("/compute/shared", { server: one, method: "POST", json: { one: first, other: second } });
      if (shared) warning = text;
    } catch (error) {
      warning = `Cannot check whether two steps share a device: ${error.message}`;
    }
    if (!warning) continue;
    for (const step of [one, other]) found[step] = [...new Set([...(found[step] || []), warning])];
  }
  if (question !== meetingsAsked) return;
  meetings = found;
  for (const step of Object.keys(STEPS)) status(`${step}Meeting`, (meetings[step] || []).join(" "), true);
}

// The newest question of each step; an older answer is dropped.
const asked = { train: 0, generate: 0 };

const gigabytes = (bytes) => `${(bytes / 1e9).toFixed(1)} GB`;
const parameters = (count) => (count < 1e6 ? `${Math.round(count / 1e3)} thousand` : `${(count / 1e6).toFixed(1)} million`);
const describe = (size) => (size
  ? `${parameters(size.parameter_count)} parameters · about ${gigabytes(size.training_bytes)} of memory to train, ${gigabytes(size.generation_bytes)} to generate (estimates).`
  : "");

// Show under `id` why the cards chosen for `step` cannot hold a model, and under
// `sizeId` how large it is. `model` is its `model_id` and, for one still to be
// created, its `shape`; null if there is nothing to ask about.
export async function warnFit(id, step, model, sizeId) {
  const question = ++asked[step];
  const choice = chosen(step);
  let warning = "";
  let size = "";
  if (model && choice) {
    try {
      const answer = await request("/models/transformer/fit", {
        method: "POST", server: step, json: { ...model, ...choice, work: step },
      });
      warning = answer.warning || "";
      size = describe(answer.size);
    } catch (error) {
      warning = `Cannot check the model's size: ${error.message}`;
    }
  }
  if (question !== asked[step]) return;
  status(id, warning, true);
  if (sizeId) status(sizeId, size);
}

function select(step, part, label, options, value, pick) {
  const id = `${step}${part}`;
  const field = element("select", { id, className: "form-select dark-input" }, [
    new Option("Select", ""),
    ...options.map((option) => Object.assign(new Option(option.missing ? `${option.name} (${option.why || "not available"})` : option.name, option.id), { disabled: !!option.missing, title: option.missing || "" })),
  ]);
  field.value = value;
  field.addEventListener("change", () => {
    pick(field.value);
    show();
    emit("placeschanged", step);
  });
  return element("div", {}, [element("label", { className: "field-label", htmlFor: id, textContent: label }), field]);
}

function cardLine(step, card, picked) {
  const input = element("input", {
    type: several(step) ? "checkbox" : "radio",
    name: `cards-${step}`, value: card.label, checked: picked.includes(card.label), disabled: !card.usable,
  });
  input.addEventListener("change", () => {
    const names = [...input.closest("[data-cards]").querySelectorAll("input:checked")].map((box) => box.value);
    localStorage.setItem(cardsKey(step), JSON.stringify(names));
    show();
    emit("placeschanged", step);
  });
  const size = card.memory_total_bytes ? ` · ${gigabytes(card.memory_total_bytes)}` : "";
  return element("label", { className: "check-line" }, [input, ` ${card.label}${size}${card.usable ? "" : " (not usable)"}`]);
}

// Why the step's machine has not said what it computes on, or "".
function unknown(step) {
  const machine = where(step);
  if (!machine) return "Choose where first.";
  if (machine === BROWSER || listed.has(machine)) return "";
  return tokenOf(machine) ? "This server does not answer: check it under Settings." : "Enter this server's token under Settings.";
}

function note(step) {
  if (unknown(step)) return unknown(step);
  // What a machine lacks, and why.
  return backends(step).filter((backend) => backend.missing && !(backend.id === "cpu" && /ENABLE_CPU=1/.test(backend.missing))).map((backend) => `${backend.name}: ${backend.missing}`).join(" ");
}


function draw(host) {
  const step = host.dataset.place;

  // For recordings every way there is stands in this list, so that none of them
  // has to be looked for.
  const offers = (text) => (step === "process" ? ` · ${text}` : "");
  const here_ = "This browser";

  const machines = [
    { id: BROWSER, name: here_ + offers(frames(step) ? "CPU" : "CPU or WebGPU") },
    ...list().map((server) => ({
      id: server.id,
      name: nameOf(server) + offers("original files or decoded audio"),
    })),
  ];

  if (!list().length) {
    machines.push({
      id: "none",
      name: `A server${offers("original files or decoded audio")}`,
      missing: "add one under Settings",
      why: "add one under Settings",
    });
  }

  const picked = chosenCards(step).map((card) => card.label);

  // Create the card container and put data-cards on the actual
  // parent of the checkboxes.
  const cardHost = element(
    "div",
    {},
    cards(step).length > 1
      ? cards(step).map((card) => cardLine(step, card, picked))
      : []
  );

  cardHost.dataset.cards = step;

  host.replaceChildren(
    element("div", { className: "form-grid" }, [
      select(
        step,
        "Where",
        `Where (${STEPS[step]})`,
        machines,
        where(step),
        (value) => setWhere(step, value)
      ),
      select(
        step,
        "Backend",
        "Backend",
        backends(step),
        backendOf(step),
        (value) => localStorage.setItem(backendKey(step), value)
      ),
    ]),
    cardHost,
    element("p", {
      className: "panel-description",
      textContent: note(step),
    }),
    element("p", {
      id: `${step}Meeting`,
      className: "inline-status is-error",
      textContent: (meetings[step] || []).join(" "),
    })
  );
}

/*
function draw(host) {
  const step = host.dataset.place;
  // For recordings every way there is stands in this list, so that none of them
  // has to be looked for.
  const offers = (text) => (step === "process" ? ` · ${text}` : "");
  const here_ = "This browser";
  const machines = [
    { id: BROWSER, name: here_ + offers(frames(step) ? "CPU" : "CPU or WebGPU") },
    ...list().map((server) => ({ id: server.id, name: nameOf(server) + offers("original files or decoded audio") })),
  ];
  if (!list().length) machines.push({ id: "none", name: `A server${offers("original files or decoded audio")}`, missing: "add one under Settings", why: "add one under Settings" });
  const picked = chosenCards(step).map((card) => card.label);
  host.replaceChildren(
    element("div", { className: "form-grid" }, [
      select(step, "Where", `Where (${STEPS[step]})`, machines, where(step), (value) => setWhere(step, value)),
      select(step, "Backend", "Backend", backends(step), backendOf(step), (value) => localStorage.setItem(backendKey(step), value)),
    ]),
    element("div", {}, cards(step).length > 1 ? cards(step).map((card) => cardLine(step, card, picked)) : []),
    element("p", { className: "panel-description", textContent: note(step) }),
    element("p", { id: `${step}Meeting`, className: "inline-status is-error", textContent: (meetings[step] || []).join(" ") }),
  );
  host.lastElementChild.previousElementSibling.dataset.cards = step;
}
*/
function show() {
  for (const host of document.querySelectorAll("[data-place]")) draw(host);
  for (const hint of document.querySelectorAll("[data-cardhint]")) {
    const step = hint.dataset.cardhint;
    hint.textContent = !where(step) ? "Choose where this runs." : choiceMissing(step) ? "Choose what computes." : "";
  }
  emit("cardschanged");
  showMeetings();
}

export function setCards(id, found) {
  if (found) listed.set(id, found);
  else listed.delete(id);
  show();
}

on("trainerchange", show);
on("serverschanged", show);
show();
detect().then((found) => {
  here = found;
  show();
  emit("herechanged");
});
