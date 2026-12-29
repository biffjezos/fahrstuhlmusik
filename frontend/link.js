// The status light: whether the servers answer and accept the token, and
// whether anything went wrong lately. A click or tap says why.
import { connection } from "./http.js?v=dev";
import { byId, chosenServer, nameOf, STEPS } from "./servers.js?v=dev";
import { $, element, on } from "./ui.js?v=dev";

const PING_EVERY = 10000;
const PING_LIMIT = 8000;
const SLOW = 3000;
// How long an error keeps the light yellow.
const RECENT = 60000;
// While training, this many pings in a row are missed before it turns red.
const MISSES = 3;

const links = {};
const busy = new Set();

const fresh = (key) => ({ key, answered: false, asked: false, misses: 0, ping: null, rejected: false, problem: null, pinging: false });

// The link to a server as it is set up now, or null without an address and token.
function link(server) {
  let target;
  try {
    target = connection(server);
  } catch {
    delete links[server];
    return null;
  }
  const key = `${target.base}\n${target.token}`;
  if (links[server]?.key !== key) links[server] = fresh(key);
  return links[server];
}

function judge(server) {
  const state = link(server);
  if (!state) return ["red", "Not connected: no address and API token in Settings."];
  if (state.rejected) return ["red", "Not connected: the server rejected the API token."];
  if (!state.asked) return ["red", "Checking the connection…"];
  const lost = state.misses >= (busy.size ? MISSES : 1);
  if (!state.answered || lost) return ["red", "Not connected: the server cannot be reached."];
  if (state.misses) return ["yellow", "The connection is unstable: the server did not answer."];
  if (state.problem && Date.now() - state.problem.at < RECENT) return ["yellow", "The server reported an error."];
  if (state.ping > SLOW) return ["yellow", "The connection is slow."];
  return ["green", "Connected."];
}

const LABELS = { red: "Not connected", yellow: "Unstable", green: "Connected" };
const WORST = ["red", "yellow", "green"];

// The servers some step is set to run on.
const inUse = () => [...new Set(Object.keys(STEPS).map((step) => chosenServer(step)?.id).filter(Boolean))];

const named = (id) => nameOf(byId(id));

function show() {
  const servers = inUse();
  const judged = servers.map((server) => [server, ...judge(server)]);
  const colour = WORST.find((name) => judged.some((entry) => entry[1] === name)) || "red";
  const light = $("linkStatus");
  if (light) {
    light.dataset.link = colour;
    light.title = judged.map(([server, , why]) => (servers.length > 1 ? `${named(server)}: ${why}` : why)).join("\n")
      || "Not connected: no server is in use.";
  }
  const label = $("linkLabel");
  if (label) label.textContent = LABELS[colour];
  const details = $("linkDetails");
  if (!details) return;
  details.replaceChildren(...judged.map(([server, , why]) => {
    const state = links[server];
    const lines = [why];
    if (typeof state?.ping === "number" && !state.misses) lines.push(`Ping ${Math.round(state.ping)} ms.`);
    if (state?.problem) lines.push(`Last error, ${new Date(state.problem.at).toLocaleTimeString()}: ${state.problem.message}`);
    return element("div", {}, [
      element("strong", { textContent: named(server) }),
      ...lines.map((line) => element("div", { textContent: line })),
    ]);
  }));
}

async function ping(server) {
  const state = link(server);
  if (!state || state.pinging) return show();
  state.pinging = true;
  const { base } = connection(server);
  const began = performance.now();
  try {
    // The route is public: the token is not sent.
    await self.serverRequest(base, "", "/health", { signal: AbortSignal.timeout(PING_LIMIT) });
    Object.assign(state, { answered: true, misses: 0, ping: performance.now() - began });
  } catch (error) {
    state.misses += 1;
    state.problem = { at: Date.now(), message: `Ping failed: ${error.message}` };
  }
  state.asked = true;
  state.pinging = false;
  show();
}

function pingAll() {
  for (const server of inUse()) ping(server);
  show();
}

on("serveranswer", ({ server, path }) => {
  const state = link(server);
  // The health check needs no token, so it says nothing about it.
  if (state && path !== "/health") state.rejected = false;
  show();
});

on("serverfailure", ({ server, error }) => {
  const state = link(server);
  // "Not found" is an ordinary answer to a question about what is there.
  if (!state || error.status === 404) return show();
  if (error.status === 401) state.rejected = true;
  state.problem = { at: Date.now(), message: error.message };
  // No status: the request did not get through. Ask whether the server is there.
  if (!error.status) ping(server);
  show();
});

on("busy", ({ source, running }) => {
  if (running) busy.add(source);
  else busy.delete(source);
  show();
});

on("serverschanged", pingAll);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) pingAll();
});
setInterval(() => {
  if (!document.hidden) pingAll();
}, PING_EVERY);
pingAll();
