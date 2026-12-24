const backendUrl = document.getElementById("backendUrl");
const backendToken = document.getElementById("backendToken");
const connectionStatus = document.getElementById("connectionStatus");
backendUrl.value = sessionStorage.getItem("backendUrl") || "";
backendToken.value = sessionStorage.getItem("backendToken") || "";
const previousCheck = sessionStorage.getItem("backendHealthCheck");
if (backendUrl.value.trim()) connectionStatus.textContent = previousCheck && sessionStorage.getItem("backendHealthCheckUrl") === backendUrl.value.trim() ? (previousCheck === "ok" ? "Connection checked successfully in this browser session." : "Last connection check failed.") : "Backend URL saved in this browser session.";
function connectionHeaders(){ const token=backendToken.value.trim(); return token ? {Authorization:`Bearer ${token}`} : {}; }
document.getElementById("saveConnection").addEventListener("click",()=>{ const url=backendUrl.value.trim().replace(/\/+$/,""); sessionStorage.setItem("backendUrl",url); sessionStorage.setItem("backendToken",backendToken.value.trim()); backendUrl.value=url; sessionStorage.removeItem("backendHealthCheck"); sessionStorage.removeItem("backendHealthCheckUrl"); connectionStatus.textContent=url?"Connection settings saved.":"Enter a backend URL."; });
document.getElementById("checkConnection").addEventListener("click",async()=>{ const url=backendUrl.value.trim().replace(/\/+$/,""); if(!url){connectionStatus.textContent="Enter a backend URL first.";return;} connectionStatus.textContent="Checking backend…"; try{const response=await fetch(`${url}/health`,{headers:connectionHeaders()}); if(!response.ok) throw new Error(`HTTP ${response.status}`); const health=await response.json(); connectionStatus.textContent=(health.status==="ok"||health.healthy?"Connection successful.":"Backend responded successfully.")+(health.build?` Server build ${health.build}.`:""); sessionStorage.setItem("backendHealthCheck","ok"); sessionStorage.setItem("backendHealthCheckUrl",url); }catch(error){connectionStatus.textContent=`Connection failed: ${error.message}`; sessionStorage.setItem("backendHealthCheck","failed"); sessionStorage.setItem("backendHealthCheckUrl",url);} });

const DEFAULTS = {
  batchSize: 128,
  sampleRate: 22050,
  fftSize: 1024,
  hopSize: 256,
  maxFrequency: 4000,
  generationSeconds: 12,
  temperature: 0.8
};

const $ = (id) => document.getElementById(id);
const numericFields = Object.keys(DEFAULTS);

function readSessionSettings() {
  try {
    return { ...DEFAULTS, ...JSON.parse(sessionStorage.getItem("appSettings") || "{}") };
  } catch {
    return { ...DEFAULTS };
  }
}

function showStatus(message, bad = false) {
  const element = $("settingsStatus");
  element.textContent = message;
  element.className = `small mt-3 ${bad ? "text-danger" : "text-success"}`;
}

function populate(settings) {
  for (const key of numericFields) {
    $(key).value = settings[key];
  }
}

function collect() {
  const settings = {};
  for (const key of numericFields) {
    settings[key] = Number($(key).value);
  }
  return settings;
}

function validate(settings) {
  if (!Number.isInteger(settings.batchSize) || settings.batchSize < 2 || settings.batchSize > 50000) {
    return "Batch size must be an integer between 2 and 50,000 frames.";
  }
  if (settings.sampleRate !== 22050) {
    return "The current Spectral Analysis backend requires a 22,050 Hz sample rate.";
  }
  if (![512, 1024, 2048, 4096].includes(settings.fftSize)) {
    return "Choose a supported FFT size.";
  }
  if (settings.hopSize !== settings.fftSize / 4) {
    return "The current Spectral Analysis backend requires hop size to equal one quarter of the FFT size.";
  }
  if (!Number.isInteger(settings.maxFrequency) || settings.maxFrequency < 1000 || settings.maxFrequency > Math.min(11025, settings.sampleRate / 2)) {
    return "Maximum analysis frequency must be at least 1,000 Hz and no higher than the supported Nyquist frequency (11,025 Hz).";
  }
  if (!Number.isInteger(settings.generationSeconds) || settings.generationSeconds < 2 || settings.generationSeconds > 600) {
    return "Generation duration must be between 2 and 600 seconds.";
  }
  if (!Number.isFinite(settings.temperature) || settings.temperature < 0.1 || settings.temperature > 2) {
    return "Temperature must be between 0.1 and 2.0.";
  }
  return "";
}

$("settingsForm").addEventListener("submit", (event) => {
  event.preventDefault();
  const settings = collect();
  const error = validate(settings);
  if (error) {
    showStatus(error, true);
    return;
  }

  try {
    sessionStorage.setItem("appSettings", JSON.stringify(settings));
    showStatus("Settings saved for this browser session.");
  } catch (storageError) {
    showStatus(`Could not save settings: ${storageError.message}`, true);
  }
});

$("resetSettings").addEventListener("click", () => {
  populate(DEFAULTS);
  try {
    sessionStorage.setItem("appSettings", JSON.stringify(DEFAULTS));
    showStatus("Default settings restored for this session.");
  } catch (error) {
    showStatus(`Could not save defaults: ${error.message}`, true);
  }
});

populate(readSessionSettings());

// The model library address outlives the browser session.
$("modelLibraryUrl").value = localStorage.getItem("modelLibraryUrl") || "";
$("modelLibraryUrl").placeholder = "https://raw.githubusercontent.com/biffjezos/fahrstuhlmusik/main/models/index.json";
$("modelLibraryUrl").addEventListener("change", () => {
  const url = $("modelLibraryUrl").value.trim();
  if (url) localStorage.setItem("modelLibraryUrl", url);
  else localStorage.removeItem("modelLibraryUrl");
  showStatus("Model library address saved in this browser.");
});
