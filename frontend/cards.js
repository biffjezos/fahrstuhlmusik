// What a server computes on: which backend and which of its cards train, and
// which generate. Nothing is chosen by default, except a server's only usable
// card.
import { request, SERVERS, separate } from "./http.js?v=dev";
import { element, emit, on, status } from "./ui.js?v=dev";

// Each server's backends as it lists them; null while they are not known.
const listed = { train: null, generate: null };

const serverFor = (role) => (role === "generate" && separate() ? "generate" : "train");
const trainer = () => window.Trainers.selected().id;
// Only a Transformer step can be shared by several cards, and only CUDA's.
const several = (role) => role === "train" && trainer() === "transformer";
const shared = (entry) => entry.backend === "cuda";
const key = (role) => `cards.${role}.${trainer()}.${sessionStorage.getItem(SERVERS[serverFor(role)].url) || ""}`;

// Every card of every backend. A choice belongs to the backend, number and name.
const entries = (role) => (listed[serverFor(role)] || []).flatMap((backend) => backend.cards.map((card) => ({
  ...card, backend: backend.backend, label: `${backend.name} ${card.card}: ${card.name}`,
})));

function chosenEntries(role) {
  const usable = entries(role).filter((entry) => entry.usable);
  if (!usable.length) return [];
  const stored = JSON.parse(localStorage.getItem(key(role)) || "[]");
  const found = usable.filter((entry) => stored.includes(entry.label));
  const valid = found.length === stored.length
    && (found.length === 1 || (several(role) && found.every(shared)));
  if (found.length && valid) return found;
  // A choice that no longer matches is dropped.
  if (stored.length) localStorage.removeItem(key(role));
  return usable.length === 1 ? usable : [];
}

// What is chosen for `role`, as a request names it, or null.
export function chosen(role) {
  const found = chosenEntries(role);
  return found.length ? { backend: found[0].backend, cards: found.map((entry) => entry.card) } : null;
}

// True if the server's cards are known and the choice is still to be made.
export const cardsMissing = (role) => listed[serverFor(role)] !== null && !chosen(role);

// The newest question of each role; an older answer is dropped.
const asked = { train: 0, generate: 0 };

const gigabytes = (bytes) => `${(bytes / 1e9).toFixed(1)} GB`;
const parameters = (count) => (count < 1e6 ? `${Math.round(count / 1e3)} thousand` : `${(count / 1e6).toFixed(1)} million`);
const describe = (size) => (size
  ? `${parameters(size.parameter_count)} parameters · about ${gigabytes(size.training_bytes)} of memory to train, ${gigabytes(size.generation_bytes)} to generate (estimates).`
  : "");

// Show under `id` why the cards chosen for `role` cannot hold a model, and under
// `sizeId` how large it is. `model` is its `model_id` and, for one still to be
// created, its `shape`; null if there is nothing to ask about.
export async function warnFit(id, role, model, sizeId) {
  const question = ++asked[role];
  const cards = chosen(role);
  let warning = "";
  let size = "";
  if (model && cards) {
    try {
      const answer = await request("/models/transformer/fit", {
        method: "POST", server: role, json: { ...model, ...cards, work: role },
      });
      warning = answer.warning || "";
      size = describe(answer.size);
    } catch (error) {
      warning = `Cannot check the model's size: ${error.message}`;
    }
  }
  if (question !== asked[role]) return;
  status(id, warning, true);
  if (sizeId) status(sizeId, size);
}

function choose(host, role, input) {
  const all = entries(role);
  const entry = all.find((candidate) => candidate.label === input.value);
  // Cards that cannot share a step replace one another.
  for (const box of host.querySelectorAll("input:checked")) {
    const other = all.find((candidate) => candidate.label === box.value);
    if (box !== input && input.checked && !(shared(entry) && shared(other))) box.checked = false;
  }
  const names = [...host.querySelectorAll("input:checked")].map((box) => box.value);
  localStorage.setItem(key(role), JSON.stringify(names));
  show();
}

function line(host, role, entry, picked) {
  const input = element("input", {
    type: several(role) ? "checkbox" : "radio", name: `cards-${role}`, value: entry.label,
    checked: picked.includes(entry.label), disabled: !entry.usable,
  });
  input.addEventListener("change", () => choose(host, role, input));
  const size = entry.memory_total_bytes ? ` · ${(entry.memory_total_bytes / 1e9).toFixed(1)} GB` : "";
  return element("label", { className: "check-line" }, [input, ` ${entry.label}${size}${entry.usable ? "" : " (not usable)"}`]);
}

function show() {
  for (const host of document.querySelectorAll("[data-cards]")) {
    const role = host.dataset.cards;
    const backends = listed[serverFor(role)];
    const picked = chosenEntries(role).map((entry) => entry.label);
    host.replaceChildren(
      ...entries(role).map((entry) => line(host, role, entry, picked)),
      // A backend without cards says why.
      ...(backends || []).filter((backend) => !backend.cards.length).map((backend) =>
        element("div", { className: "panel-description" }, [`${backend.name}: not available. ${backend.reason || ""}`])),
    );
    if (!backends) host.textContent = "Connect the server to see what it computes on.";
  }
  for (const hint of document.querySelectorAll("[data-cardhint]")) {
    const role = hint.dataset.cardhint;
    const usable = entries(role).some((entry) => entry.usable);
    hint.textContent = !cardsMissing(role) ? ""
      : usable ? "Choose what computes in Settings." : "This server has nothing to compute on.";
  }
  emit("cardschanged");
}

export function setCards(server, backends) {
  listed[server] = backends;
  show();
}

on("trainerchange", show);
on("serverschanged", show);
show();
