// The one authorized backend request and browser download, shared by the pages' scripts.
import { emit } from "./ui.js?v=dev";

// Where the address and token of the two servers are kept. Without a
// generation server of its own, generation uses the training server.
export const SERVERS = {
  train: { url: "backendUrl", token: "backendToken", name: "training server" },
  generate: { url: "generationUrl", token: "generationToken", name: "generation server" },
};

const address = (server) => (sessionStorage.getItem(SERVERS[server].url) || "").replace(/\/+$/, "").toLowerCase();

// True if generation has a server of its own: the same address is the same server.
export const separate = () => !!address("generate") && address("generate") !== address("train");

export function connection(server = "train") {
  const keys = SERVERS[server === "generate" && !separate() ? "train" : server];
  const base = (sessionStorage.getItem(keys.url) || "").replace(/\/+$/, "");
  const token = sessionStorage.getItem(keys.token) || "";
  if (!base) throw new Error("Add your backend URL in Settings first.");
  // Every route but the health check needs it, so nothing is sent without one.
  if (!token) throw new Error("Enter the server's API token in Settings first.");
  return { base, token };
}

// JSON responses are returned parsed; anything else as the Response.
export async function request(path, { server = "train", ...options } = {}) {
  const { base, token } = connection(server);
  const used = server === "generate" && separate() ? "generate" : "train";
  try {
    const answer = await self.serverRequest(base, token, path, options);
    emit("serveranswer", { server: used, path });
    return answer;
  } catch (error) {
    // A request given up on by the page is no fault of the server.
    if (error.name !== "AbortError") emit("serverfailure", { server: used, error });
    throw error;
  }
}

export async function blobRequest(path, options) {
  return (await request(path, options)).blob();
}

// The newest file of a model.
// The server `role` talks to, if one is connected.
export function connectedTo(role) {
  try {
    return connection(role).base;
  } catch {
    return null;
  }
}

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
