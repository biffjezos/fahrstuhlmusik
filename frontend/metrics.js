// The numbers of a running job: tiles, their formats and the card's load.
import { request } from "./http.js?v=dev";
import { element } from "./ui.js?v=dev";

export const number = (value, digits = 0) => typeof value === "number"
  ? value.toLocaleString("en", { minimumFractionDigits: digits, maximumFractionDigits: digits })
  : null;

export function duration(seconds) {
  if (typeof seconds !== "number") return null;
  const total = Math.round(seconds);
  const [h, m, s] = [Math.floor(total / 3600), Math.floor(total / 60) % 60, total % 60];
  if (h) return `${h} h ${m} min`;
  return m ? `${m} min ${s} s` : `${s} s`;
}

// One tile per value that is known.
export function tiles(host, values) {
  host.replaceChildren(...values.filter(([, value]) => value !== null && value !== undefined && value !== "").map(([label, value]) =>
    element("div", { className: "col-6 col-lg-3" }, [element("small", { textContent: label }), element("strong", { textContent: String(value) })])));
}

// What the cards at work are doing now; empty if the server cannot tell.
export async function gpuTiles(server, cards = []) {
  if (!cards.length) return [];
  let loads;
  try {
    loads = await request("/diagnostics/gpu-load", { server });
  } catch {
    return [];
  }
  const gigabytes = (bytes) => number(typeof bytes === "number" ? bytes / 1e9 : null, 1);
  const known = (value, unit) => (value === null || value === undefined ? null : `${value}${unit}`);
  return loads.filter((load) => cards.includes(load.card)).flatMap((load) => {
    const own = cards.length > 1 ? `CARD ${load.card} ` : "GPU ";
    return [
      [`${own}LOAD`, known(load.utilization_percent, " %")],
      [`${own}MEMORY`, load.memory_used_bytes ? `${gigabytes(load.memory_used_bytes)} / ${gigabytes(load.memory_total_bytes)} GB` : null],
      [`${own}TEMPERATURE`, known(load.temperature_celsius, " °C")],
      [`${own}POWER`, known(number(load.power_watts), " W")],
    ];
  });
}
