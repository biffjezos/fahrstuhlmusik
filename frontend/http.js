// The one authorized backend request and browser download, shared by the pages' scripts.
export function connection() {
  const base = (sessionStorage.getItem("backendUrl") || "").replace(/\/+$/, "");
  const token = sessionStorage.getItem("backendToken") || "";
  if (!base) throw new Error("Add your backend URL in Settings first.");
  return { base, token };
}

// JSON responses are returned parsed; anything else as the Response.
export async function request(path, options = {}) {
  const { base, token } = connection();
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
      message = parsed?.error?.message || parsed?.message || raw;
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

export function save(blob, name) {
  const url = URL.createObjectURL(blob);
  const link = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
