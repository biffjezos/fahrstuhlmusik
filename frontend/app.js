// The single page: views, the server connection and the dashboard. Each view's
// behaviour lives in its own module.
import { $, emit, notify, on } from "./ui.js?v=dev";
import "./settings.js?v=dev";
import { backendOf } from "./places.js?v=dev";
import { BROWSER, chosenServer, nameOf, where } from "./servers.js?v=dev";
import { startServers } from "./servers-view.js?v=dev";
import "./library.js?v=dev";
import "./datasets.js?v=dev";
import "./server-recordings.js?v=dev";
import "./manifests.js?v=dev";
import "./music.js?v=dev";
import "./train.js?v=dev";
import "./generate.js?v=dev";
import "./link.js?v=dev";
import { duration, tiles } from "./metrics.js?v=dev";

window.addEventListener("error", (event) => notify(event.error?.message || event.message || "Unexpected error."));
window.addEventListener("unhandledrejection", (event) => notify(event.reason?.message || String(event.reason)));


const backendNames = { cpu: "CPU", cuda: "CUDA", vulkan: "Vulkan", webgpu: "WebGPU" };

function backendSummary(step) {
  const machine = where(step);
  if (!machine) return "not set - not set";
  const server = machine === BROWSER ? null : chosenServer(step);
  const location = machine === BROWSER ? "This browser" : server ? nameOf(server) : "not set";
  const backend = backendOf(step);
  return `${location} - ${backendNames[backend] || (backend ? backend.toUpperCase() : "not set")}`;
}

function showDashboardBackends() {
  const training = $("dashboardTrainingBackend");
  const generation = $("dashboardGenerationBackend");
  if (training) training.textContent = backendSummary("train");
  if (generation) generation.textContent = backendSummary("generate");
}

on("cardschanged", showDashboardBackends);
on("serverschanged", showDashboardBackends);
on("trainerchange", showDashboardBackends);
showDashboardBackends();

const views = [...document.querySelectorAll("[data-view]")];

function showView() {
  let name = location.hash.slice(1);
  // The recordings are one of the libraries.
  if (name === "recordings") {
    showLibrary(name);
    name = "models";
  }
  const view = views.find((node) => node.dataset.view === name) || views[0];
  for (const node of views) node.hidden = node !== view;
  for (const link of document.querySelectorAll(".side-nav a")) {
    link.classList.toggle("active", link.hash === `#${view.dataset.view}`);
  }
  $("pageTitle").textContent = view.dataset.title;
  window.scrollTo(0, 0);
  emit("viewshown", view.dataset.view);
}

window.addEventListener("hashchange", showView);

// Which of the libraries is shown; the choice is kept.
function showLibrary(name) {
  localStorage.setItem("library", name);
  for (const pane of document.querySelectorAll("[data-library]")) pane.hidden = pane.dataset.library !== name;
  for (const choice of document.querySelectorAll("[data-show-library]")) {
    choice.setAttribute("aria-pressed", String(choice.dataset.showLibrary === name));
  }
}
for (const choice of document.querySelectorAll("[data-show-library]")) {
  choice.addEventListener("click", () => showLibrary(choice.dataset.showLibrary));
}
showLibrary(localStorage.getItem("library") || "models");

on("datasetschanged", ({ library, total, processed, seconds, size, artists }) => {
  const figures = [
    ["RECORDINGS", total],
    ["PROCESSED", processed],
    ["AUDIO", duration(seconds)],
    ["FILE SIZE", size],
    ["ARTISTS", artists],
  ];
  tiles($("libraryRecordings"), figures);
  $("trainRecordings").textContent = `Library “${library}”: ${total ? `${processed} of ${total} recording(s) processed.` : "no recordings yet."}`;
});


const FOCUS_VIEWS = new Set(["dashboard", "train", "generate", "settings"]);

function pageCards(view) {
  return [...view.querySelectorAll(".panel, .settings-card")]
    .filter((panel) => panel.closest("[data-view]") === view);
}

function syncFocusButtons(view) {
  const open = new Set(pageCards(view).filter((panel) => {
    const body = panel.querySelector(".panel-body");
    return body && !body.hidden;
  }).map((panel) => panel.dataset.focusCard));
  for (const button of view.querySelectorAll(".page-card-menu [data-focus-card]")) {
    button.setAttribute("aria-pressed", String(open.has(button.dataset.focusCard)));
  }
}

function setPanelOpen(panel, open, sync = true) {
  const body = panel.querySelector(".panel-body");
  const toggle = panel.querySelector(".panel-collapse-toggle");
  if (!body || !toggle) return;
  const view = panel.closest("[data-view]");
  if (open && view && FOCUS_VIEWS.has(view.dataset.view)) {
    for (const other of pageCards(view)) {
      if (other !== panel) setPanelOpen(other, false, false);
    }
  }
  body.hidden = !open;
  const icon = toggle.querySelector("i");
  icon.className = open ? "bi bi-chevron-down" : "bi bi-chevron-right";
  toggle.setAttribute("aria-expanded", String(open));
  toggle.setAttribute("aria-label", open ? "Collapse card" : "Expand card");
  panel.classList.toggle("is-collapsed", !open);
  if (sync && view && FOCUS_VIEWS.has(view.dataset.view)) syncFocusButtons(view);
}

function enhancePanel(panel) {
  if (panel.dataset.enhanced === "true") return;
  const heading = [...panel.children].find((node) =>
    node.matches(".panel-kicker, h3, h2, .panel-top"));
  if (!heading) return;
  panel.dataset.enhanced = "true";
  const head = document.createElement("div");
  head.className = "panel-heading-row";
  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "panel-collapse-toggle";
  toggle.setAttribute("aria-label", "Expand card");
  toggle.setAttribute("aria-expanded", "false");
  const icon = document.createElement("i");
  icon.className = "bi bi-chevron-right";
  icon.setAttribute("aria-hidden", "true");
  toggle.append(icon);
  const body = document.createElement("div");
  body.className = "panel-body";
  body.hidden = true;
  for (const child of [...panel.children]) {
    if (child === heading) head.append(child);
    else body.append(child);
  }
  head.append(toggle);
  panel.append(head, body);
  panel.classList.add("is-collapsed");
  toggle.addEventListener("click", () => setPanelOpen(panel, body.hidden));
}

function enhancePanels(root = document) {
  if (root.matches?.(".panel, .settings-card")) enhancePanel(root);
  root.querySelectorAll?.(".panel, .settings-card").forEach(enhancePanel);
}

function focusLabel(panel) {
  const heading = panel.querySelector(
    ".panel-heading-row > .panel-kicker, .panel-heading-row > h2, .panel-heading-row > h3, .panel-heading-row > .panel-top",
  );
  const label = heading?.textContent.replace(/\\s+/g, " ").trim();
  return label ? label.toLocaleLowerCase().replace(/(^|[\\s([{/-])([a-z])/g, (_, before, letter) =>
    before + letter.toLocaleUpperCase()) : "Card";
}

function updateFocusMenus() {
  for (const name of FOCUS_VIEWS) {
    const view = views.find((node) => node.dataset.view === name);
    if (!view) continue;
    let menu = view.querySelector(".page-card-menu");
    if (!menu) {
      menu = document.createElement("div");
      menu.className = "col-12 button-row page-card-menu";
      menu.setAttribute("role", "group");
      menu.setAttribute("aria-label", `${view.dataset.title} card focus`);
      view.prepend(menu);
    }
    const cards = pageCards(view).filter((panel) => !panel.hidden);
    menu.replaceChildren(...cards.map((panel, index) => {
      const id = `${name}-card-${index}`;
      panel.dataset.focusCard = id;
      const body = panel.querySelector(".panel-body");
      if (!body) return null;
      if (!body.id) body.id = `${id}-body`;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "btn-outline-custom";
      button.textContent = focusLabel(panel);
      button.dataset.focusCard = id;
      button.setAttribute("aria-controls", body.id);
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", () => setPanelOpen(panel, true));
      return button;
    }).filter(Boolean));
    menu.hidden = cards.length === 0;
    syncFocusButtons(view);
  }
}

enhancePanels();
updateFocusMenus();
on("trainerchange", () => {
  const settingsView = views.find((node) => node.dataset.view === "settings");
  if (settingsView) for (const panel of pageCards(settingsView)) setPanelOpen(panel, false, false);
  updateFocusMenus();
});
new MutationObserver((records) => {
  let focusCardsChanged = false;
  for (const record of records) for (const node of record.addedNodes) {
    if (node.nodeType !== Node.ELEMENT_NODE) continue;
    if (node.matches?.(".panel, .settings-card") || node.querySelector?.(".panel, .settings-card")) {
      focusCardsChanged = true;
    }
    enhancePanels(node);
  }
  if (focusCardsChanged) updateFocusMenus();
}).observe(document.querySelector(".main-content"), { childList: true, subtree: true });

showView();
startServers();
