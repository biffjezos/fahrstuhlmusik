// Generated music: the songs kept in this browser and those on each server.
import { blobRequest, connectedTo, request, save } from "./http.js?v=dev";
import { list, nameOf } from "./servers.js?v=dev";
import { $, button, element, emptyState, on, status } from "./ui.js?v=dev";

const DATABASE = "fahrstuhlmusik-songs";
const STORE = "songs";
const say = (message, bad) => status("musicStatus", message, bad);

// One transaction on the store; gives the result of the request `work` makes.
async function transact(mode, work) {
  const db = await new Promise((resolve, reject) => {
    const open = indexedDB.open(DATABASE, 1);
    open.onupgradeneeded = () => open.result.createObjectStore(STORE, { keyPath: "name" });
    open.onerror = () => reject(open.error);
    open.onsuccess = () => resolve(open.result);
  });
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE, mode);
    const asked = work(transaction.objectStore(STORE));
    transaction.oncomplete = () => { db.close(); resolve(asked.result); };
    transaction.onabort = () => { db.close(); reject(transaction.error || new Error("The browser refused to store it.")); };
  });
}

export async function keepSong(name, blob) {
  const record = { name, added: Date.now() };
  const put = (more) => transact("readwrite", (store) => store.put({ ...record, ...more }));
  // Some browsers fail to store a file and still store its bytes.
  await put({ blob }).catch(async () => put({ bytes: await blob.arrayBuffer(), type: blob.type }));
  await showLocal();
}

const megabytes = (bytes) => `${(bytes / 1e6).toFixed(1)} MB`;

// A player with the song, and the address it holds freed with the next one.
function play(player, blob) {
  URL.revokeObjectURL(player.src);
  player.src = URL.createObjectURL(blob);
  player.hidden = false;
  // The browser may refuse to play by itself; the player stays usable.
  player.play().catch(() => {});
}

function copyToGenerate(name, blob) {
  const panel = $("copiedSong");
  if (panel) panel.hidden = false;
  const label = $("copiedSongName");
  if (label) label.textContent = name;
  play($("copiedSongPlayer"), blob);
  location.hash = "#generate";
}

function row(title, bytes, actions) {
  return element("div", { className: "button-row model-row" }, [
    element("div", {}, [
      element("strong", { textContent: title }),
      element("div", { className: "small-muted", textContent: megabytes(bytes) }),
    ]),
    element("div", { className: "row-actions" }, actions),
  ]);
}

const attempt = (tell, work) => async () => {
  try {
    await work();
  } catch (error) {
    tell(error.message, true);
  }
};

async function showLocal() {
  const songs = await transact("readonly", (store) => store.getAll()).catch((error) => {
    say(`Cannot read the songs kept here: ${error.message}`, true);
    return [];
  });
  songs.sort((a, b) => b.added - a.added);
  for (const song of songs) song.blob ||= new Blob([song.bytes], { type: song.type });
  $("localSongs").replaceChildren(...songs.map(({ name, blob }) => row(name, blob.size, [
    button("Play", () => play($("musicPlayer"), blob)),
    button("Copy to Generate", () => copyToGenerate(name, blob)),
    button("Save to file", () => save(blob, name), "btn-outline-custom"),
    button("Delete", attempt(say, async () => {
      if (!confirm(`Delete "${name}" from this browser?`)) return;
      await transact("readwrite", (store) => store.delete(name));
      await showLocal();
    }), "btn-danger-quiet"),
  ])));
  if (!songs.length) $("localSongs").replaceChildren(emptyState("No music kept here yet."));
}

// Only the newest listing is shown.
let asked = 0;

async function showServers() {
  const question = ++asked;
  const panels = list().filter((server) => connectedTo(server.id)).map((server) => {
    const id = `songsOn-${server.id}`;
    const line = element("div", { id, className: "inline-status", role: "status", textContent: "Asking the server…" });
    const found = element("div", { className: "model-list" });
    const node = element("div", { className: "panel mt-3" }, [
      element("div", { className: "panel-kicker", textContent: `ON ${nameOf(server).toUpperCase()}` }),
      line,
      found,
    ]);
    return { server, id, node, found };
  });
  $("serverSongs").replaceChildren(...(panels.length ? panels.map((panel) => panel.node) : [emptyState("No connected server has music to show yet.")]));
  await Promise.all(panels.map(async ({ server, id, found }) => {
    const tell = (message, bad) => status(id, message, bad);
    const path = (name) => `/songs/${encodeURIComponent(name)}`;
    const fetched = async (name) => {
      tell(`Downloading ${name}…`);
      const blob = await blobRequest(path(name), { server: server.id });
      tell("");
      return blob;
    };
    try {
      const songs = await request("/songs", { server: server.id });
      if (question !== asked) return;
      found.replaceChildren(...songs.map(({ name, bytes }) => row(name, bytes, [
        button("Play", attempt(tell, async () => play($("musicPlayer"), await fetched(name)))),
        button("Copy to browser", attempt(tell, async () => {
          await keepSong(name, await fetched(name));
          tell(`${name} is in this browser.`);
        })),
        button("Save to file", attempt(tell, async () => save(await fetched(name), name)), "btn-outline-custom"),
        button("Delete", attempt(tell, async () => {
          if (!confirm(`Delete "${name}" from ${nameOf(server)}?`)) return;
          await request(path(name), { server: server.id, method: "DELETE" });
          await showServers();
        }), "btn-danger-quiet"),
      ])));
      tell(songs.length ? `${songs.length} song(s).` : "No music on this server.");
    } catch (error) {
      tell(error.status === 404 ? "This server is an earlier build and keeps no music." : error.message, true);
    }
  }));
}

$("loadSong").addEventListener("click", () => $("loadSongFile").click());
$("loadSongFile").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (!file) return;
  await attempt(say, async () => {
    await keepSong(file.name, file);
    say(`Loaded ${file.name}.`);
  })();
});

function show() {
  if ($("serverSongs").closest("[data-view]").hidden) return;
  showLocal();
  showServers();
}
on("viewshown", show);
on("connected", show);
on("serverschanged", show);
document.querySelector('[data-show-library="music"]').addEventListener("click", show);
show();
