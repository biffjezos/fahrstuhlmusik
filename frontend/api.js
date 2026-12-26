// The one authorized request to a server, for the page and its service worker.
// JSON answers are returned parsed, anything else as the Response; a refusal
// is an Error that carries the status.
self.serverRequest = async (base, token, path, { json, headers, ...options } = {}) => {
  const all = new Headers(headers);
  if (token) all.set("Authorization", `Bearer ${token}`);
  if (json !== undefined) {
    all.set("Content-Type", "application/json");
    options.body = JSON.stringify(json);
  }
  const response = await fetch(`${base}${path}`, { ...options, headers: all });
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
    const failed = new Error(`${response.status} ${response.statusText}: ${message || "Request failed"}`);
    failed.status = response.status;
    throw failed;
  }
  if (response.status === 204) return null;
  const type = response.headers.get("content-type") || "";
  return type.includes("application/json") ? response.json() : response;
};
