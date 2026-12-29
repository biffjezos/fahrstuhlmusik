// Settings: the list of servers, each with its connection test and, under
// "Advanced", its GPU check. Elsewhere: the selectors that pick one of them.
import { request } from "./http.js?v=dev";
import { setCards } from "./places.js?v=dev";
import { gpuCheck } from "./gpu-check.js?v=dev";
import { addServer, byId, changeServer, chosenServer, list, nameOf, removeServer, setToken, tokenOf } from "./servers.js?v=dev";
import { $, element, emptyState, emit, invalid, on, status } from "./ui.js?v=dev";

// What a successful test of the server chosen for a step sets off.
const CONNECTED = { train: "connected", generate: "generationconnected" };

// Each entry's row and the outcome of its last test.
const rows = new Map();

// The list or a choice changed.
function changed() {
  const empty = $("serverListEmpty");
  if (empty) empty.hidden = list().length > 0;
  emit("serverschanged");
}

function announce(id) {
  const { capabilities } = rows.get(id);
  if (!capabilities) return;
  for (const [step, event] of Object.entries(CONNECTED)) {
    if (chosenServer(step)?.id === id) emit(event, { capabilities });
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
    announce(id);
  } catch (error) {
    if (attempt !== row.attempt) return;
    const reason = error instanceof TypeError
      ? `the server cannot be reached (${error.message}). Check the address, that it is running and its allowed origin.`
      : error.message;
    show(`Not connected: ${reason}`, true);
  }
}

function field(label, type, value, id, extra = {}) {
  const input = element("input", { type, className: "form-control dark-input", value, id: `${label.replace(/ .*/, "").toLowerCase()}-${id}`, ...extra });
  return { input, node: element("div", { className: "col-12 col-md-4" }, [element("label", { className: "field-label form-label", htmlFor: input.id, textContent: label }), input]) };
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
  const card = element("div", { className: "panel server-entry card" }, [
    element("div", { className: "panel-kicker card-title text-uppercase", textContent: `SERVER · ${nameOf(server).toUpperCase()}` }),
    element("div", { className: "row g-3" }, [name.node, url.node, token.node]),
    line,
    element("div", { className: "button-row" }, [again, remove]),
    gpuCheck(id),
  ]);
  const node = element("div", { className: "col-12" }, [card]);
  rows.set(id, { node, status: line.id, attempt: 0, capabilities: null });
  $("serverList").append(node);

  name.input.addEventListener("change", () => {
    changeServer(id, { name: name.input.value.trim() });
    const heading = node.querySelector(".panel-kicker");
    if (heading) heading.textContent = `SERVER · ${nameOf(byId(id)).toUpperCase()}`;
    changed();
  });
  url.input.addEventListener("change", () => {
    url.input.value = url.input.value.trim().replace(/\/+$/, "");
    invalid(url.input, url.input.checkValidity() ? "" : url.input.validationMessage);
    if (!url.input.checkValidity()) return;
    const moved = changeServer(id, { url: url.input.value });
    const heading = node.querySelector(".panel-kicker");
    if (heading) heading.textContent = `SERVER · ${nameOf(byId(id)).toUpperCase()}`;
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

// Another server chosen for a step is as good as a newly connected one.
on("placeschanged", (step) => {
  const server = chosenServer(step);
  emit("serverschanged");
  if (server && rows.has(server.id)) announce(server.id);
});

$("addServer").addEventListener("click", () => {
  const server = addServer();
  addRow(server);
  status(rows.get(server.id).status, "Enter the server's address.");
  changed();
  $(`name-${server.id}`).focus();
});

export function startServers() {
  for (const server of list()) addRow(server);
  const empty = $("serverListEmpty");
  if (empty && !list().length) empty.textContent = "No server yet.";
  changed();
  for (const id of rows.keys()) test(id);
}
