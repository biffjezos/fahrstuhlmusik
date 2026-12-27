// A server's GPU check and its log to copy, under "Advanced" of its entry.
import { request } from "./http.js?v=dev";
import { element } from "./ui.js?v=dev";

export function gpuCheck(server) {
  const button = (text, className) => element("button", { type: "button", className, textContent: text });
  const run = button("Check GPUs", "btn-outline-custom");
  const cancel = button("Cancel", "btn-outline-custom");
  const copy = button("Copy log", "btn-outline-custom");
  const status = element("div", { className: "inline-status" });
  status.setAttribute("role", "status");
  const output = element("pre", { className: "form-control log", hidden: true });
  cancel.disabled = true;
  copy.disabled = true;
  const details = element("details", { className: "advanced" }, [
    element("summary", { textContent: "Advanced" }),
    element("div", { className: "button-row" }, [run, cancel, copy]),
    status,
    output,
  ]);
  let timer = null;

  async function refresh() {
    clearTimeout(timer);
    try {
      const report = await request("/diagnostics/gpu-check", { server });
      output.textContent = report.log;
      output.hidden = !report.log;
      copy.disabled = !report.log;
      run.disabled = report.running;
      cancel.disabled = !report.running;
      if (report.running) {
        status.textContent = "Checking the GPUs… this can take several minutes.";
        if (details.isConnected) timer = setTimeout(refresh, 2000);
      } else if (report.passed === true) status.textContent = "All cards passed.";
      else if (report.passed === false) status.textContent = "The check did not pass. See the log.";
      else status.textContent = report.log ? "Log of an earlier check." : "No check has run yet.";
    } catch (error) {
      status.textContent = error.message;
    }
  }

  async function send(path) {
    try {
      await request(path, { server, method: "POST" });
    } catch (error) {
      status.textContent = error.message;
      return;
    }
    await refresh();
  }

  details.addEventListener("toggle", () => {
    if (details.open) refresh();
  });
  run.addEventListener("click", () => send("/diagnostics/gpu-check"));
  cancel.addEventListener("click", () => send("/diagnostics/gpu-check/cancel"));
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(output.textContent);
      status.textContent = "Log copied.";
    } catch {
      status.textContent = "Copying failed. Select the log and copy it by hand.";
    }
  });
  return details;
}
