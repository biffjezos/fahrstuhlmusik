// Which of a server's graphics cards train and which generate. Nothing is
// chosen by default, except a server's only usable card.
import { SERVERS, separate } from "./http.js?v=dev";
import { element, emit, on } from "./ui.js?v=dev";

// Each server's cards as it lists them; null while they are not known.
const listed = { train: null, generate: null };

const serverFor = (role) => (role === "generate" && separate() ? "generate" : "train");
const trainer = () => window.Trainers.selected().id;
// Only a Transformer step can be shared by several cards.
const several = (role) => role === "train" && trainer() === "transformer";
// A choice belongs to one server's card of that number and name.
const label = (card) => `${card.card}: ${card.name}`;
const key = (role) => `cards.${role}.${trainer()}.${sessionStorage.getItem(SERVERS[serverFor(role)].url) || ""}`;

// The numbers of the cards chosen for `role`.
export function chosenCards(role) {
  const usable = (listed[serverFor(role)] || []).filter((card) => card.usable);
  if (!usable.length) return [];
  const stored = JSON.parse(localStorage.getItem(key(role)) || "[]");
  const listedStill = stored.every((name) => usable.some((card) => label(card) === name));
  if (stored.length && listedStill && (several(role) || stored.length === 1)) {
    return usable.filter((card) => stored.includes(label(card))).map((card) => card.card);
  }
  // A choice that no longer matches is dropped.
  if (stored.length) localStorage.removeItem(key(role));
  return usable.length === 1 ? [usable[0].card] : [];
}

// True if the server's cards are known and the choice is still to be made.
export const cardsMissing = (role) => listed[serverFor(role)] !== null && !chosenCards(role).length;

function show() {
  for (const host of document.querySelectorAll("[data-cards]")) {
    const role = host.dataset.cards;
    const cards = listed[serverFor(role)];
    const chosen = chosenCards(role);
    host.replaceChildren(...(cards || []).map((card) => {
      const input = element("input", {
        type: several(role) ? "checkbox" : "radio", name: `cards-${role}`, value: label(card),
        checked: chosen.includes(card.card), disabled: !card.usable,
      });
      input.addEventListener("change", () => {
        const names = [...host.querySelectorAll("input:checked")].map((box) => box.value);
        localStorage.setItem(key(role), JSON.stringify(names));
        show();
      });
      const size = card.memory_total_bytes ? ` · ${(card.memory_total_bytes / 1e9).toFixed(1)} GB` : "";
      return element("label", { className: "check-line" }, [input, ` ${label(card)}${size}${card.usable ? "" : " (not usable)"}`]);
    }));
    if (!cards) host.textContent = "Connect the server to see its cards.";
  }
  for (const hint of document.querySelectorAll("[data-cardhint]")) {
    const role = hint.dataset.cardhint;
    const usable = (listed[serverFor(role)] || []).some((card) => card.usable);
    hint.textContent = !cardsMissing(role) ? ""
      : usable ? "Choose a graphics card in Settings." : "This server has no usable graphics card.";
  }
  emit("cardschanged");
}

export function setCards(server, cards) {
  listed[server] = cards;
  show();
}

on("trainerchange", show);
on("serverschanged", show);
show();
