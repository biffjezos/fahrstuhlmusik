// Settings: check the installed GPUs on the server and show the log to copy.
import { request } from "./http.js?v=20261223-shared";

const element = (id) => document.getElementById(id);
const status = element("gpuCheckStatus");
const output = element("gpuCheckLog");
let timer = null;

async function refresh() {
  clearTimeout(timer);
  try {
    const report = await request("/diagnostics/gpu-check");
    output.textContent = report.log;
    output.hidden = !report.log;
    element("gpuCheckCopy").disabled = !report.log;
    element("gpuCheckRun").disabled = report.running;
    element("gpuCheckCancel").disabled = !report.running;
    if (report.running) {
      status.textContent = "Checking the GPUs… this can take several minutes.";
      timer = setTimeout(refresh, 2000);
    } else if (report.passed === true) status.textContent = "All cards passed.";
    else if (report.passed === false) status.textContent = "The check did not pass. See the log.";
    else status.textContent = report.log ? "Log of an earlier check." : "No check has run yet.";
  } catch (error) {
    status.textContent = error.message;
  }
}

async function send(path) {
  try {
    await request(path, { method: "POST" });
  } catch (error) {
    status.textContent = error.message;
    return;
  }
  await refresh();
}

element("gpuCheckRun").addEventListener("click", () => send("/diagnostics/gpu-check"));
element("gpuCheckCancel").addEventListener("click", () => send("/diagnostics/gpu-check/cancel"));
element("gpuCheckCopy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(output.textContent);
    status.textContent = "Log copied.";
  } catch {
    status.textContent = "Copying failed. Select the log and copy it by hand.";
  }
});
if (sessionStorage.getItem("backendUrl")) refresh();
