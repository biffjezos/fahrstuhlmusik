// What each connected server holds of the recordings.
import { connectedTo, request } from "./http.js?v=dev";
import { list, nameOf } from "./servers.js?v=dev";
import { forgetServerAudio, nameOfAudio } from "./datasets.js?v=dev";
import { $, button, element, emptyState, on, status } from "./ui.js?v=dev";

const size = (bytes) => `${(bytes / 1e6).toFixed(1)} MB`;

function holdings(recording) {
  return [
    recording.audio_bytes ? `audio ${size(recording.audio_bytes)}` : "",
    recording.token_bytes ? `tokens ${size(recording.token_bytes)}` : "",
    ...recording.frames.map((fft) => `frames ${fft}`),
  ].filter(Boolean).join(" · ") || "nothing of it, only listed in a dataset";
}

function row(server, recording, say) {
  const name = nameOfAudio(recording.sha256) || recording.name || `audio ${recording.sha256.slice(0, 12)}`;
  const remove = button("Delete", async () => {
    const datasets = recording.datasets.length ? ` It is also taken out of ${recording.datasets.length} dataset(s).` : "";
    if (!confirm(`Delete "${name}" from ${nameOf(server)}, with its audio and tokens?${datasets}`)) return;
    try {
      say(`Deleting ${name}…`);
      await request(`/recordings/${recording.sha256}`, { server: server.id, method: "DELETE" });
      await forgetServerAudio(connectedTo(server.id), recording.sha256);
      await refresh();
    } catch (error) {
      say(error.message, true);
    }
  }, "btn-danger-quiet");
  return element("div", { className: "button-row model-row" }, [
    element("div", {}, [
      element("strong", { textContent: name }),
      element("div", { className: "small-muted", textContent: holdings(recording) }),
    ]),
    remove,
  ]);
}

// Only the newest listing is shown.
let asked = 0;

async function refresh() {
  const question = ++asked;
  const panels = list().filter((server) => connectedTo(server.id)).map((server) => {
    const id = `recordingsOn-${server.id}`;
    const line = element("div", { id, className: "inline-status", role: "status", textContent: "Asking the server…" });
    const found = element("div", { className: "model-list" });
    const node = element("details", { className: "panel mt-3 server-collection-card" }, [
      element("summary", { className: "panel-kicker", textContent: `ON ${nameOf(server).toUpperCase()}` }),
      line,
      found,
    ]);
    return { server, id, node, found };
  });
  $("serverRecordings").replaceChildren(...(panels.length ? panels.map((panel) => panel.node) : [element("details", { className: "panel server-collection-card" }, [element("summary", { className: "panel-kicker", textContent: "ON THE SERVER(S)" }), emptyState("Connect a server to see its recordings here.")])]));
  await Promise.all(panels.map(async ({ server, id, found }) => {
    const say = (message, bad) => status(id, message, bad);
    try {
      const recordings = await request("/recordings", { server: server.id });
      if (question !== asked) return;
      found.replaceChildren(...(recordings.length
        ? recordings.map((recording) => row(server, recording, say))
        : [emptyState("No recordings kept on this server yet.")]));
      say(recordings.length ? `${recordings.length} recording(s).` : "No recordings on this server.");
    } catch (error) {
      say(error.status === 404 ? "This server is an earlier build and cannot list its recordings." : error.message, true);
    }
  }));
}

const visible = () => !$("serverRecordings").closest("[data-view]").hidden;
const again = () => {
  if (visible()) refresh();
};

on("viewshown", again);
on("connected", again);
on("serverschanged", again);
// Processing has ended: the server holds more than before.
on("busy", ({ source, running }) => {
  if (source === "upload" && !running) again();
});
