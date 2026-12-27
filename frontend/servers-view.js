// Settings: the list of servers, each with its connection test and, under
// "Advanced", its GPU check. Elsewhere: the selectors that pick one of them.
import { request } from "./http.js?v=dev";
import { setCards } from "./cards.js?v=dev";
import { gpuCheck } from "./gpu-check.js?v=dev";
import { addServer, byId, changeServer, chooseServer, chosenServer, list, nameOf, removeServer, ROLES, setToken, tokenOf } from "./servers.js?v=dev";
import { $, element, emit, invalid, status } from "./ui.js?v=dev";

// What a successful test of the server chosen for a role sets off.
const CONNECTED = { train: "connected", generate: "generationconnected" };

// Each entry's row and the outcome of its last test.
const rows = new Map();

const isChosen = (role, id) => chosenServer(role)?.id === id;

function showDashboard() {
  const server = chosenServer("train");
  const row = server && rows.get(server.id);
  $("dashboardBackend").textContent = !row ? "Not connected" : row.capabilities ? "Connected" : "Not connected";
}

function fillSelectors() {
  for (const select of document.querySelectorAll("[data-server]")) {
    select.replaceChildren(new Option("Select a server", ""), ...list().map((server) => new Option(nameOf(server), server.id)));
    select.value = chosenServer(select.dataset.server)?.id || "";
  }
}

// The list or a choice changed.
function changed() {
  fillSelectors();
  $("serverListEmpty").hidden = list().length > 0;
  showDashboard();
  emit("serverschanged");
}

function announce(id) {
  const { capabilities } = rows.get(id);
  if (!capabilities) return;
  for (const role of Object.keys(ROLES)) {
    if (isChosen(role, id)) emit(CONNECTED[role], { capabilities });
  }
}

async function test(id) {
  const row = rows.get(id);
  const server = byId(id);
  const attempt = ++row.attempt;
  const show = (message, bad = false) => status(row.status, message, bad);
  // What the address or token before answered is not this one's.
  row.capabilities = null;
  setCards(id, null);
  changed();
  if (!server.url) return show("Enter the server's address.");
  if (!tokenOf(id)) return show("Enter the API token.", true);
  show("Testing the connection…");
  try {
    const health = await request("/health", { server: id });
    // An authorized route: a wrong token is found here.
    const capabilities = await request("/capabilities", { server: id });
    if (attempt !== row.attempt) return;
    row.capabilities = capabilities;
    show(`Connected. Server build ${health.build}.`);
    setCards(id, capabilities.backends);
    showDashboard();
    announce(id);
  } catch (error) {
    if (attempt !== row.attempt) return;
    const reason = error instanceof TypeError
      ? `the server cannot be reached (${error.message}). Check the address, that it is running and its allowed origin.`
      : error.message;
    show(`Not connected: ${reason}`, true);
    showDashboard();
  }
}

function field(label, type, value, id, extra = {}) {
  const input = element("input", { type, className: "form-control dark-input", value, id: `${label.replace(/ .*/, "").toLowerCase()}-${id}`, ...extra });
  return { input, node: element("div", {}, [element("label", { className: "field-label", htmlFor: input.id, textContent: label }), input]) };
}

function addRow(server) {
  const { id } = server;
  const name = field("Name", "text", server.name, id, { autocomplete: "off" });
  const url = field("Address", "url", server.url, id, { autocomplete: "off", placeholder: "https://your-backend.example" });
  const token = field("API token", "password", tokenOf(id), id, { autocomplete: "new-password" });
  url.input.dataset.serverField = "url";
  token.input.dataset.serverField = "token";
  const again = element("button", { type: "button", className: "btn-outline-custom", textContent: "Test connection" });
  const remove = element("button", { type: "button", className: "btn-danger-quiet", textContent: "Remove" });
  const line = element("div", { className: "inline-status", id: `server-status-${id}` });
  line.setAttribute("role", "status");
  const node = element("li", { className: "server-entry" }, [
    element("div", { className: "form-grid" }, [name.node, url.node, token.node]),
    line,
    element("div", { className: "button-row" }, [again, remove]),
    gpuCheck(id),
  ]);
  rows.set(id, { node, status: line.id, attempt: 0, capabilities: null });
  $("serverList").append(node);

  name.input.addEventListener("change", () => {
    changeServer(id, { name: name.input.value.trim() });
    changed();
  });
  url.input.addEventListener("change", () => {
    url.input.value = url.input.value.trim().replace(/\/+$/, "");
    invalid(url.input, url.input.checkValidity() ? "" : url.input.validationMessage);
    if (!url.input.checkValidity()) return;
    const moved = changeServer(id, { url: url.input.value });
    if (moved) token.input.value = "";
    test(id).then(() => {
      if (moved) status(line.id, "This is another server. Enter its API token.", true);
    });
  });
  token.input.addEventListener("change", () => {
    setToken(id, token.input.value.trim());
    test(id);
  });
  again.addEventListener("click", () => test(id));
  remove.addEventListener("click", () => {
    rows.get(id).attempt += 1;
    rows.delete(id);
    node.remove();
    removeServer(id);
    setCards(id, null);
    changed();
    for (const other of rows.keys()) announce(other);
  });
}

for (const select of document.querySelectorAll("[data-server]")) {
  select.addEventListener("change", () => {
    chooseServer(select.dataset.server, select.value);
    changed();
    if (select.value) announce(select.value);
  });
}

$("addServer").addEventListener("click", () => {
  const server = addServer();
  addRow(server);
  status(rows.get(server.id).status, "Enter the server's address.");
  changed();
  $(`name-${server.id}`).focus();
});

export function startServers() {
  for (const server of list()) addRow(server);
  changed();
  for (const id of rows.keys()) test(id);
}
