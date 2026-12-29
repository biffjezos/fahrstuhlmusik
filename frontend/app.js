// The single page: views, the server connection and the dashboard. Each view's
// behaviour lives in its own module.
import { $, emit, on } from "./ui.js?v=dev";
import "./settings.js?v=dev";
import "./places.js?v=dev";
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
import { activeBackend } from "./places.js?v=dev";

const views = [...document.querySelectorAll("[data-view]")];

function showView(name = "dashboard") {
  // The recordings are one of the libraries.
  if (name === "recordings") {
    showLibrary(name);
    name = "libraries";
  }
  const view = views.find((node) => node.dataset.view === name) || views[0];
  for (const node of views) node.hidden = node !== view;
  for (const link of document.querySelectorAll(".side-nav a")) {
    link.classList.toggle("active", link.dataset.viewLink === view.dataset.view);
  }
  const pageTitle = $("pageTitle");
  if (pageTitle) pageTitle.textContent = view.dataset.title;
  window.scrollTo(0, 0);
  emit("viewshown", view.dataset.view);
}

window.addEventListener("navigateview", (event) => {
  const name = event.detail?.view || "dashboard";
  if (name === "libraries" && event.detail?.library) showLibrary(event.detail.library);
  showView(name);
});
for (const link of document.querySelectorAll("[data-view-link]")) {
  link.addEventListener("click", (event) => {
    event.preventDefault();
    if (link.dataset.libraryTarget) showLibrary(link.dataset.libraryTarget);
    showView(link.dataset.viewLink);
  });
}

// Which of the libraries is shown; the choice is kept.
function showLibrary(name) {
  localStorage.setItem("library", name);
  for (const pane of document.querySelectorAll("[data-library]")) pane.hidden = pane.dataset.library !== name;
  for (const choice of document.querySelectorAll("[data-show-library]")) {
    choice.setAttribute("aria-pressed", String(choice.dataset.showLibrary === name));
  }
  const actionTitles = {
    models: "NEW MODEL",
    recordings: "NEW COLLECTION",
    manifests: "NEW TRAINING MANIFEST",
    music: "NEW MUSIC",
    servers: "NEW SERVER",
  };
  const actionHeading = document.querySelector(`[data-library="${name}"] > .panel .panel-kicker`);
  if (actionHeading && actionTitles[name]) actionHeading.textContent = actionTitles[name];
}
for (const choice of document.querySelectorAll("[data-show-library]")) {
  choice.addEventListener("click", () => showLibrary(choice.dataset.showLibrary));
}
showLibrary(localStorage.getItem("library") || "models");
on("nocollections", () => showLibrary("recordings"));

on("datasetschanged", ({ library, total, processed, seconds, size, artists }) => {
  const figures = [
    ["RECORDINGS", total],
    ["PROCESSED", processed],
    ["AUDIO", duration(seconds)],
    ["FILE SIZE", size],
    ["ARTISTS", artists],
  ];
  tiles($("libraryRecordings"), figures);
  const trainRecordings = $("trainRecordings");
  if (trainRecordings) trainRecordings.textContent = `Library “${library}”: ${total ? `${processed} of ${total} recording(s) processed.` : "no recordings yet."}`;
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
  toggle.setAttribute("aria-label", "Expand card");
  toggle.setAttribute("aria-expanded", "false");
  toggle.innerHTML = '<i class="bi bi-chevron-right" aria-hidden="true"></i>';
  const body = document.createElement("div");
  body.className = "panel-body";
  body.hidden = true;
  panel.classList.add("is-collapsed");
  for (const child of [...panel.children]) {
    if (child === heading) head.append(child);
    else body.append(child);
  }
  head.append(toggle);
  panel.append(head, body);
  toggle.addEventListener("click", () => {
    const collapsed = !body.hidden;
    body.hidden = collapsed;
    toggle.innerHTML = collapsed ? '<i class="bi bi-chevron-right" aria-hidden="true"></i>' : '<i class="bi bi-chevron-down" aria-hidden="true"></i>';
    toggle.setAttribute("aria-expanded", String(!collapsed));
    toggle.setAttribute("aria-label", collapsed ? "Expand card" : "Collapse card");
    panel.classList.toggle("is-collapsed", collapsed);
  });
}
function enhancePanels(root = document) {
  if (root.matches?.(".panel")) enhancePanel(root);
  root.querySelectorAll?.(".panel").forEach(enhancePanel);
}
function selectSettingsContext() {
  enhancePanels();
  $("settingsContextSwitch")?.querySelector("button")?.click();
}
on("settingscontextsrendered", selectSettingsContext);
enhancePanels();
selectSettingsContext();
new MutationObserver((records) => {
  for (const record of records) for (const node of record.addedNodes) {
    if (node.nodeType === Node.ELEMENT_NODE) enhancePanels(node);
  }
}).observe(document.querySelector(".main-content"), { childList: true, subtree: true });

function showActiveBackends() {
  const training = $("dashboardTrainingBackend");
  const generation = $("dashboardGenerationBackend");
  if (training) training.textContent = activeBackend("train");
  if (generation) generation.textContent = activeBackend("generate");
}
on("placeschanged", showActiveBackends);
on("cardschanged", showActiveBackends);
on("serverschanged", showActiveBackends);
on("trainerchange", showActiveBackends);
on("herechanged", showActiveBackends);
showActiveBackends();

// Each page's toolbar selects one of its first-level cards, just like the library contexts.
for (const button of document.querySelectorAll("[data-card-target]")) {
  button.addEventListener("click", () => {
    const section = button.closest("[data-view]");
    for (const card of section.querySelectorAll("[data-first-card]")) {
      card.hidden = card.dataset.firstCard !== button.dataset.cardTarget;
    }
    for (const choice of section.querySelectorAll("[data-card-target]")) {
      choice.setAttribute("aria-pressed", String(choice === button));
    }
  });
}

showView("dashboard");
startServers();
