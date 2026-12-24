// The loss curve of a training job, with a table of the same points.
import { element } from "./ui.js?v=dev";

const SERIES = [
  { key: "loss", label: "Training loss", color: "#3987e5" },
  { key: "validation", label: "Validation loss", color: "#d95926" },
];
const WIDTH = 720;
const HEIGHT = 220;
const LEFT = 56;
const BOTTOM = 24;
const TOP = 8;

const svg = (tag, attributes = {}) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  return node;
};

function text(x, y, content, anchor = "start") {
  const node = svg("text", { x, y, "text-anchor": anchor, class: "chart-text" });
  node.textContent = content;
  return node;
}

// `points` are { step, loss, validation } in step order.
export function lossChart(host, points) {
  const usable = points.filter((point) => typeof point.loss === "number");
  if (usable.length < 2) return host.replaceChildren();
  const values = usable.flatMap((point) => SERIES.map((s) => point[s.key])).filter((v) => typeof v === "number");
  const low = Math.min(...values);
  const high = Math.max(...values, low + 1e-6);
  const first = usable[0].step;
  const last = usable.at(-1).step;
  const x = (step) => LEFT + (step - first) / Math.max(1, last - first) * (WIDTH - LEFT - 8);
  const y = (value) => TOP + (high - value) / (high - low) * (HEIGHT - TOP - BOTTOM);

  const plot = svg("svg", { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, role: "img", "aria-label": "Loss over training steps" });
  for (const value of [low, (low + high) / 2, high]) {
    plot.append(svg("line", { x1: LEFT, x2: WIDTH - 8, y1: y(value), y2: y(value), class: "chart-grid" }),
      text(LEFT - 8, y(value) + 4, value.toFixed(3), "end"));
  }
  plot.append(text(LEFT, HEIGHT - 6, `step ${first}`), text(WIDTH - 8, HEIGHT - 6, `step ${last}`, "end"));
  for (const series of SERIES) {
    const own = usable.filter((point) => typeof point[series.key] === "number");
    if (!own.length) continue;
    plot.append(svg("polyline", {
      points: own.map((p) => `${x(p.step)},${y(p[series.key])}`).join(" "),
      fill: "none", stroke: series.color, "stroke-width": 2, "stroke-linejoin": "round",
    }));
    if (own.length === 1) plot.append(svg("circle", { cx: x(own[0].step), cy: y(own[0][series.key]), r: 4, fill: series.color }));
  }
  const cursor = svg("line", { y1: TOP, y2: HEIGHT - BOTTOM, class: "chart-cursor", visibility: "hidden" });
  plot.append(cursor);

  const readout = element("div", { className: "chart-readout", textContent: "Point at the curve to read its values." });
  const describe = (point) => [`Step ${point.step}`, ...SERIES.filter((s) => typeof point[s.key] === "number")
    .map((s) => `${s.label} ${point[s.key].toFixed(4)}`)].join(" · ");
  plot.addEventListener("pointermove", (event) => {
    const box = plot.getBoundingClientRect();
    const at = (event.clientX - box.left) / box.width * WIDTH;
    const nearest = usable.reduce((a, b) => (Math.abs(x(b.step) - at) < Math.abs(x(a.step) - at) ? b : a));
    cursor.setAttribute("x1", x(nearest.step));
    cursor.setAttribute("x2", x(nearest.step));
    cursor.setAttribute("visibility", "visible");
    readout.textContent = describe(nearest);
  });

  const legend = element("div", { className: "chart-legend" }, SERIES.map((series) => {
    const key = element("span", { className: "chart-key" });
    key.style.background = series.color;
    return element("span", {}, [key, series.label]);
  }));
  const open = host.querySelector("details")?.open ?? false;
  const table = element("details", { className: "advanced", open }, [
    element("summary", { textContent: "Latest values" }),
    ...usable.slice(-20).reverse().map((point) => element("div", { className: "small-muted", textContent: describe(point) })),
  ]);
  host.replaceChildren(legend, plot, readout, table);
}
