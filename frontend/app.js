// The single page: views, the server connection and the dashboard. Each view's
// behaviour lives in its own module.
import { request, separate, SERVERS } from "./http.js?v=dev";
import { $, emit, invalid, notify, on, status } from "./ui.js?v=dev";
import "./settings.js?v=dev";
import { setCards } from "./cards.js?v=dev";
import "./library.js?v=dev";
import "./datasets.js?v=dev";
import "./transformer.js?v=dev";
import "./generate.js?v=dev";
import "./spectral.js?v=dev";
import "./gpu-check.js?v=dev";
import "./link.js?v=dev";
import { duration, tiles } from "./metrics.js?v=dev";

window.addEventListener("error", (event) => notify(event.error?.message || event.message || "Unexpected error."));
window.addEventListener("unhandledrejection", (event) => notify(event.reason?.message || String(event.reason)));

const views = [...document.querySelectorAll("[data-view]")];

function showView() {
  const name = location.hash.slice(1);
  const view = views.find((node) => node.dataset.view === name) || views[0];
  for (const node of views) node.hidden = node !== view;
  for (const link of document.querySelectorAll(".side-nav a")) {
    link.classList.toggle("active", link.hash === `#${view.dataset.view}`);
  }
  $("crumb").textContent = view.querySelector("h2").textContent.toUpperCase();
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

// What each server's settings show and what its connection sets off.
const PANELS = {
  train: {
    status: "connectionStatus",
    empty: "No backend configured.",
    shown: (text) => { $("dashboardBackend").textContent = text; },
    event: "connected",
  },
  generate: {
    status: "generationConnectionStatus",
    empty: "Generation uses the training server.",
    shown: () => {},
    event: "generationconnected",
  },
};

// Returns the function to run whenever this server's address or token changed.
function serverFields(server) {
  const panel = PANELS[server];
  const keys = SERVERS[server];
  const url = $(keys.url);
  const token = $(keys.token);
  const owner = `${keys.token}Origin`;
  let attempt = 0;
  url.value = sessionStorage.getItem(keys.url) || "";
  token.value = sessionStorage.getItem(keys.token) || "";

  const show = (message, dashboard, bad = false) => {
    status(panel.status, message, bad);
    panel.shown(dashboard);
  };

  async function connect() {
    url.value = url.value.trim().replace(/\/+$/, "");
    invalid(url, url.checkValidity() ? "" : url.validationMessage);
    if (!url.checkValidity()) return;
    // A token is only sent to the server it was entered for, so another address
    // drops it before anything is requested.
    const origin = url.value ? new URL(url.value).origin : "";
    const entered = sessionStorage.getItem(owner);
    const foreign = origin && entered && entered !== origin && token.value;
    if (foreign) token.value = "";
    sessionStorage.setItem(keys.token, token.value.trim());
    if (!token.value) sessionStorage.removeItem(owner);
    else if (origin) sessionStorage.setItem(owner, origin);
    sessionStorage.setItem(keys.url, url.value);
    const current = ++attempt;
    // The cards of the address before are not this one's.
    setCards(server, null);
    if (!url.value) {
      show(panel.empty, "Not connected");
      emit("serverschanged");
      return;
    }
    emit("serverschanged");
    if (foreign) return show("This is another server. Enter its API token.", "Not connected", true);
    const same = server === "generate" && !separate();
    if (!same && !token.value) return show("Enter the API token.", "Not connected", true);
    show("Testing the connection…", "Checking…");
    try {
      const health = await request("/health", { server });
      // An authorized route: a wrong token is found here.
      const capabilities = await request("/capabilities", { server });
      if (current !== attempt) return;
      const note = same ? " The same server as training, with its token." : "";
      show(`Connected. Server build ${health.build}.${note}`, "Connected");
      setCards(server, capabilities.backends);
      emit(panel.event, { capabilities });
    } catch (error) {
      if (current !== attempt) return;
      const reason = error instanceof TypeError
        ? `the server cannot be reached (${error.message}). Check the address, that it is running and its allowed origin.`
        : error.message;
      show(`Not connected: ${reason}`, "Not connected", true);
    }
  }

  url.addEventListener("change", connect);
  token.addEventListener("change", () => {
    // Typed now, so it belongs to the address shown.
    sessionStorage.removeItem(owner);
    connect();
  });
  return connect;
}

const connections = Object.keys(PANELS).map(serverFields);

on("modelsloaded", (models) => {
  const trainer = window.Trainers.selected().id;
  const own = models.filter((model) => model.type === trainer);
  $("dashboardModelCount").textContent = String(own.length);
  $("dashboardModel").textContent = own[0]?.model_id || "No model yet";
});
on("datasetschanged", ({ total, processed, seconds, size, artists }) => {
  const figures = [
    ["RECORDINGS", total],
    ["PROCESSED", processed],
    ["AUDIO", duration(seconds)],
    ["PROCESSED SIZE", size],
    ["ARTISTS", artists],
  ];
  tiles($("dashboardRecordings"), total ? figures : []);
  tiles($("libraryRecordings"), figures);
  $("dashboardDatasetCount").textContent = total ? `${processed} of ${total} processed` : "0";
  $("trainRecordings").textContent = total ? `${processed} of ${total} recording(s) processed.` : "No recordings yet.";
});

showView();
for (const connect of connections) connect();
