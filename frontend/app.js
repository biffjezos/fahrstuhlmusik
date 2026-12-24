// The single page: views, the server connection and the dashboard. Each view's
// behaviour lives in its own module.
import { request } from "./http.js?v=dev";
import { $, emit, invalid, notify, on, status } from "./ui.js?v=dev";
import "./settings.js?v=dev";
import "./library.js?v=dev";
import "./datasets.js?v=dev";
import "./transformer.js?v=dev";
import "./transformer-generate.js?v=dev";
import "./spectral.js?v=dev";
import "./gpu-check.js?v=dev";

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

const url = $("backendUrl");
const token = $("backendToken");
url.value = sessionStorage.getItem("backendUrl") || "";
token.value = sessionStorage.getItem("backendToken") || "";

let attempt = 0;

function connectionState(message, dashboard, bad = false) {
  status("connectionStatus", message, bad);
  $("dashboardBackend").textContent = dashboard;
}

// Runs whenever the address or the token was changed, and when the page opens.
async function connect() {
  url.value = url.value.trim().replace(/\/+$/, "");
  invalid(url, url.checkValidity() ? "" : url.validationMessage);
  if (!url.checkValidity()) return;
  // A token is only sent to the server it was entered for, so another address
  // drops it before anything is requested.
  const origin = url.value ? new URL(url.value).origin : "";
  const owner = sessionStorage.getItem("backendTokenOrigin");
  const foreign = origin && owner && owner !== origin && token.value;
  if (foreign) token.value = "";
  sessionStorage.setItem("backendToken", token.value.trim());
  if (!token.value) sessionStorage.removeItem("backendTokenOrigin");
  else if (origin) sessionStorage.setItem("backendTokenOrigin", origin);
  sessionStorage.setItem("backendUrl", url.value);
  const current = ++attempt;
  if (!url.value) return connectionState("No backend configured.", "Not connected");
  if (foreign) return connectionState("This is another server. Enter its API token.", "Not connected", true);
  connectionState("Testing the connection…", "Checking…");
  try {
    const health = await request("/health");
    // An authorized route: a wrong token is found here.
    const capabilities = await request("/capabilities");
    if (current !== attempt) return;
    connectionState(`Connected. Server build ${health.build}.`, "Connected");
    emit("connected", { capabilities });
  } catch (error) {
    if (current !== attempt) return;
    const reason = error instanceof TypeError
      ? `the server cannot be reached (${error.message}). Check the address, that it is running and its allowed origin.`
      : error.message;
    connectionState(`Not connected: ${reason}`, "Not connected", true);
  }
}

url.addEventListener("change", connect);
token.addEventListener("change", () => {
  // Typed now, so it belongs to the address shown.
  sessionStorage.removeItem("backendTokenOrigin");
  connect();
});

on("modelsloaded", (models) => {
  const trainer = window.Trainers.selected().id;
  const own = models.filter((model) => model.type === trainer);
  $("dashboardModelCount").textContent = String(own.length);
  $("dashboardModel").textContent = own[0]?.model_id || "No model yet";
});
on("datasetschanged", (count) => {
  $("dashboardDatasetCount").textContent = String(count);
});

showView();
connect();
