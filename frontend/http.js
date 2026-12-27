// The one authorized backend request and browser download, shared by the pages' scripts.
import { byId, chosenServer, list, STEPS, tokenOf } from "./servers.js?v=dev";
import { emit } from "./ui.js?v=dev";

// A server is named by the step that runs on it, or by its list entry.
const entry = (server) => (server in STEPS ? chosenServer(server) : byId(server));

export function connection(server = "train") {
  const found = entry(server);
  if (!found?.url) {
    const what = STEPS[server] ? `the server for ${STEPS[server]}` : "a server";
    throw new Error(list().length ? `Choose ${what} first.` : "Add a server in Settings first.");
  }
  const token = tokenOf(found.id);
  // Every route but the health check needs it, so nothing is sent without one.
  if (!token) throw new Error("Enter the server's API token in Settings first.");
  return { base: found.url, token, id: found.id };
}

// JSON responses are returned parsed; anything else as the Response.
export async function request(path, { server = "train", ...options } = {}) {
  const { base, token, id } = connection(server);
  try {
    const answer = await self.serverRequest(base, token, path, options);
    emit("serveranswer", { server: id, path });
    return answer;
  } catch (error) {
    // A request given up on by the page is no fault of the server.
    if (error.name !== "AbortError") emit("serverfailure", { server: id, error });
    throw error;
  }
}

// A file from the server, resumed if the connection drops. `options` also takes
// `stopped`, `tell` and `progress`. A request that changes something is sent
// once.
export async function blobRequest(path, { stopped, tell, progress, ...options } = {}) {
  if (options.method) return (await request(path, options)).blob();
  return self.download(
    (from, signal) => request(from ? `${path}?from=${from}` : path, { ...options, signal }),
    { stopped, tell, progress },
  );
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
