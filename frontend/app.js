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
  toggle.setAttribute("aria-label", "Collapse card");
  toggle.setAttribute("aria-expanded", "true");
  const icon = document.createElement("i");
  icon.className = "bi bi-chevron-down";
  icon.setAttribute("aria-hidden", "true");
  toggle.append(icon);
  const body = document.createElement("div");
  body.className = "panel-body";
  for (const child of [...panel.children]) {
    if (child === heading) head.append(child);
    else body.append(child);
  }
  head.append(toggle);
  panel.append(head, body);
  toggle.addEventListener("click", () => {
    const collapsed = !body.hidden;
    body.hidden = collapsed;
    icon.className = collapsed ? "bi bi-chevron-right" : "bi bi-chevron-down";
    toggle.setAttribute("aria-expanded", String(!collapsed));
    toggle.setAttribute("aria-label", collapsed ? "Expand card" : "Collapse card");
    panel.classList.toggle("is-collapsed", collapsed);
  });
}
function enhancePanels(root = document) {
  if (root.matches?.(".panel, .settings-card")) enhancePanel(root);
  root.querySelectorAll?.(".panel, .settings-card").forEach(enhancePanel);
}
enhancePanels();
new MutationObserver((records) => {
  for (const record of records) for (const node of record.addedNodes) {
    if (node.nodeType === Node.ELEMENT_NODE) enhancePanels(node);
  }
}).observe(document.querySelector(".main-content"), { childList: true, subtree: true });

showView();
startServers();
