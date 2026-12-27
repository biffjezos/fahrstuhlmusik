// The list of servers, and which of them training and generation use. A name
// and address are kept; a token only until the tab is closed, and only for the
// address it was entered for.
const LIST = "servers";
const tokenKey = (id) => `serverToken.${id}`;
const whereKey = (step) => `where.${step}`;

// The steps that choose for themselves where they run.
export const STEPS = { process: "processing", train: "training", generate: "generation" };
export const BROWSER = "browser";

export function list() {
  try {
    return JSON.parse(localStorage.getItem(LIST) || "[]");
  } catch {
    return [];
  }
}

const keep = (servers) => localStorage.setItem(LIST, JSON.stringify(servers));

export const byId = (id) => list().find((server) => server.id === id) || null;

// Where `step` runs: "browser", a server's id, or "" while the choice is open.
// What is the only option needs no choice; only training cannot run in the
// browser, so a lone server is its only one.
export function where(step) {
  const all = list();
  const stored = localStorage.getItem(whereKey(step));
  if (stored === BROWSER || all.some((server) => server.id === stored)) return stored;
  if (!all.length) return BROWSER;
  return step === "train" && all.length === 1 ? all[0].id : "";
}

export function setWhere(step, value) {
  if (value) localStorage.setItem(whereKey(step), value);
  else localStorage.removeItem(whereKey(step));
}

// The server `step` runs on, if it runs on one.
export const chosenServer = (step) => byId(where(step));

export const tokenOf = (id) => sessionStorage.getItem(tokenKey(id)) || "";

export function setToken(id, token) {
  if (token) sessionStorage.setItem(tokenKey(id), token);
  else sessionStorage.removeItem(tokenKey(id));
}

export function addServer() {
  // A server that was the only one stays chosen when another joins it.
  for (const step of Object.keys(STEPS)) {
    const chosen = chosenServer(step);
    if (chosen) setWhere(step, chosen.id);
  }
  const server = { id: crypto.randomUUID(), name: "", url: "" };
  keep([...list(), server]);
  return server;
}

const origin = (url) => (url ? new URL(url).origin : "");

// True if the token was dropped: it is never sent to another server than the
// one it was entered for.
export function changeServer(id, change) {
  const old = byId(id);
  const moved = change.url !== undefined && old.url && origin(change.url) !== origin(old.url) && !!tokenOf(id);
  if (moved) setToken(id, "");
  keep(list().map((server) => (server.id === id ? { ...server, ...change } : server)));
  return moved;
}

export function removeServer(id) {
  keep(list().filter((server) => server.id !== id));
  setToken(id, "");
  for (const step of Object.keys(STEPS)) {
    if (localStorage.getItem(whereKey(step)) === id) setWhere(step, "");
  }
}

export const nameOf = (server) => server.name || server.url || "New server";
