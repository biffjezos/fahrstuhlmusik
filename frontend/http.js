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
  return await self.serverRequest(base, token, path, options);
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
