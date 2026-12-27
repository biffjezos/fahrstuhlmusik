// The list of servers, and which of them training and generation use. A name
// and address are kept; a token only until the tab is closed, and only for the
// address it was entered for.
const LIST = "servers";
const tokenKey = (id) => `serverToken.${id}`;
const chosenKey = (role) => `server.${role}`;

export const ROLES = { train: "training server", generate: "generation server" };

export function list() {
  try {
    return JSON.parse(localStorage.getItem(LIST) || "[]");
  } catch {
    return [];
  }
}

const keep = (servers) => localStorage.setItem(LIST, JSON.stringify(servers));

export const byId = (id) => list().find((server) => server.id === id) || null;

// The one chosen for `role`; a lone server needs no choice.
export function chosenServer(role) {
  const all = list();
  return all.find((server) => server.id === localStorage.getItem(chosenKey(role))) || (all.length === 1 ? all[0] : null);
}

export function chooseServer(role, id) {
  if (id) localStorage.setItem(chosenKey(role), id);
  else localStorage.removeItem(chosenKey(role));
}

export const tokenOf = (id) => sessionStorage.getItem(tokenKey(id)) || "";

export function setToken(id, token) {
  if (token) sessionStorage.setItem(tokenKey(id), token);
  else sessionStorage.removeItem(tokenKey(id));
}

export function addServer() {
  // A server that was the only one stays chosen when another joins it.
  for (const role of Object.keys(ROLES)) {
    const chosen = chosenServer(role);
    if (chosen) chooseServer(role, chosen.id);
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
  for (const role of Object.keys(ROLES)) {
    if (localStorage.getItem(chosenKey(role)) === id) chooseServer(role, "");
  }
}

export const nameOf = (server) => server.name || server.url || "New server";
