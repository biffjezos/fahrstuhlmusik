// The one authorized backend request and browser download, shared by the pages' scripts.
// Where the address and token of the two servers are kept. Without a
// generation server of its own, generation uses the training server.
export const SERVERS = {
  train: { url: "backendUrl", token: "backendToken", name: "training server" },
  generate: { url: "generationUrl", token: "generationToken", name: "generation server" },
};

export const separate = () => !!sessionStorage.getItem(SERVERS.generate.url);

export function connection(server = "train") {
  const keys = SERVERS[server === "generate" && !separate() ? "train" : server];
  const base = (sessionStorage.getItem(keys.url) || "").replace(/\/+$/, "");
  const token = sessionStorage.getItem(keys.token) || "";
  if (!base) throw new Error("Add your backend URL in Settings first.");
  return { base, token };
}

// JSON responses are returned parsed; anything else as the Response.
export async function request(path, { server = "train", ...options } = {}) {
  const { base, token } = connection(server);
  const headers = new Headers(options.headers || {});
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (options.json !== undefined) {
    headers.set("Content-Type", "application/json");
    options.body = JSON.stringify(options.json);
    delete options.json;
  }
  const response = await fetch(`${base}${path}`, { ...options, headers });
  if (!response.ok) {
    const raw = await response.text();
    let message = raw;
    try {
      const parsed = JSON.parse(raw);
      // The app's errors carry a message, the library's only a code.
      const error = parsed?.error;
      message = (typeof error === "string" ? error : error?.message) || parsed?.message || raw;
    } catch {
      // Not JSON: the text itself is the message.
    }
    throw new Error(`${response.status} ${response.statusText}: ${message || "Request failed"}`);
  }
  if (response.status === 204) return null;
  const type = response.headers.get("content-type") || "";
  return type.includes("application/json") ? response.json() : response;
}

export async function blobRequest(path, options) {
  return (await request(path, options)).blob();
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
