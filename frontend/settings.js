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

const DEFAULTS = Trainers.defaults();
const $ = (id) => document.getElementById(id);

// One card per group of the selected trainer's settings, built from its entry.
function render() {
  const cards = [];
  for (const trainer of Trainers.list) {
    for (const group of new Set(trainer.settings.map((s) => s.group))) {
      const card = document.createElement("section");
      card.className = "settings-card";
      card.dataset.trainer = trainer.id;
      card.hidden = trainer !== Trainers.selected();
      const title = document.createElement("h2");
      title.textContent = group;
      const row = document.createElement("div");
      row.className = "row g-3";
      for (const setting of trainer.settings.filter((s) => s.group === group)) {
        const column = document.createElement("div");
        column.className = "col-md-6";
        const label = document.createElement("label");
        label.className = "field-label";
        label.htmlFor = setting.key;
        label.textContent = setting.label;
        let field;
        if (setting.options) {
          field = document.createElement("select");
          field.className = "form-select";
          field.append(...setting.options.map((value) => new Option(value.toLocaleString("en"), value)));
        } else {
          field = document.createElement("input");
          field.className = "form-control";
          Object.assign(field, { type: "number", min: setting.min, max: setting.max, step: setting.step });
        }
        field.id = setting.key;
        column.append(label, field);
        if (setting.help) {
          const help = document.createElement("div");
          help.className = "form-text";
          help.textContent = setting.help;
          column.append(help);
        }
        row.append(column);
      }
      card.append(title, row);
      cards.push(card);
    }
  }
  $("trainerSettings").replaceChildren(...cards);
}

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
  for (const key of Object.keys(DEFAULTS)) {
    $(key).value = settings[key];
  }
}

// The selected trainer's fields; other trainers keep what they have.
function collect() {
  const settings = readSessionSettings();
  for (const { key } of Trainers.selected().settings) {
    settings[key] = Number($(key).value);
  }
  return settings;
}

function validate(settings) {
  const trainer = Trainers.selected();
  for (const { key, label, options, min, max, step } of trainer.settings) {
    const value = settings[key];
    if (options) {
      if (!options.includes(value)) return `${label}: choose one of the offered values.`;
    } else if (!Number.isFinite(value) || value < min || value > max || (step === 1 && !Number.isInteger(value))) {
      return `${label}: enter a value from ${min} to ${max}.`;
    }
  }
  return trainer.check(settings);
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

render();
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
