// The one authorized backend request and browser download, shared by the pages' scripts.
import { byId, chosenServer, list, ROLES, tokenOf } from "./servers.js?v=dev";
import { emit } from "./ui.js?v=dev";

// A server is named by its role, "train" or "generate", or by its list entry.
const entry = (server) => (server in ROLES ? chosenServer(server) : byId(server));

// True if generation and training use two different servers.
export function separate() {
  const [train, generate] = ["train", "generate"].map((role) => chosenServer(role)?.url.toLowerCase());
  return !!train && !!generate && train !== generate;
}

export function connection(server = "train") {
  const found = entry(server);
  if (!found?.url) {
    throw new Error(list().length ? `Choose the ${ROLES[server] || "server"} first.` : "Add a server in Settings first.");
  }
  const token = tokenOf(found.id);
  // Every route but the health check needs it, so nothing is sent without one.
  if (!token) throw new Error("Enter the server's API token in Settings first.");
  return { base: found.url, token, id: found.id };
}

// The status light hears of a server in use, whatever it was asked through.
function tell(name, id, detail) {
  for (const role of Object.keys(ROLES)) {
    if (chosenServer(role)?.id === id) emit(name, { server: role, ...detail });
  }
}

// JSON responses are returned parsed; anything else as the Response.
export async function request(path, { server = "train", ...options } = {}) {
  const { base, token, id } = connection(server);
  try {
    const answer = await self.serverRequest(base, token, path, options);
    tell("serveranswer", id, { path });
    return answer;
  } catch (error) {
    // A request given up on by the page is no fault of the server.
    if (error.name !== "AbortError") tell("serverfailure", id, { error });
    throw error;
  }
}

export async function blobRequest(path, options) {
  return (await request(path, options)).blob();
}

// The server `role` talks to, if one is connected.
export function connectedTo(role) {
  try {
    return connection(role).base;
  } catch {
    return null;
  }
}

// The newest file of a model.
export async function modelBlob(name, options) {
  const path = `/v1/artifacts/${encodeURIComponent(name)}`;
  const { version } = await request(path, options);
  return blobRequest(`${path}/${version}`, options);
}

export function save(blob, name) {
  const url = URL.createObjectURL(blob);
  const link = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
