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

// A connection that drops, or a proxy that cannot reach the server for a
// moment, does not end the work: `run` is tried again until the server answers
// or the person stops it. `run` must be safe to repeat.
self.untilReached = async (run, { stopped, tell }) => {
  const unreached = new Set([502, 504, 520, 521, 522, 523, 524, 530]);
  for (;;) {
    try {
      return await run();
    } catch (error) {
      const lost = error.name === "TypeError" && error.status === undefined;
      if (stopped() || !(lost || unreached.has(error.status))) throw error;
      tell(`The server does not answer (${error.message}). Trying again until it does; Stop ends it.`);
      await new Promise((resolve) => setTimeout(resolve, 3000));
      if (stopped()) throw error;
    }
  }
};
