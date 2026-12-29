// The selected trainer's settings and the address of the model library. Each is
// saved as soon as its field loses focus.
import { $, element, emit, invalid, status } from "./ui.js?v=dev";

const DEFAULTS = window.Trainers.defaults();

export function getSettings() {
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem("appSettings") || "{}") };
  } catch {
    return { ...DEFAULTS };
  }
}

function problem({ label, options, min, max, step }, value) {
  if (options) return options.includes(value) ? "" : `${label}: choose one of the offered values.`;
  if (!Number.isFinite(value) || value < min || value > max || (step === 1 && !Number.isInteger(value))) {
    return `${label}: enter a value from ${min} to ${max}. Not saved.`;
  }
  return "";
}

function input(setting) {
  const field = setting.options
    ? element("select", { className: "form-select dark-input" },
      setting.options.map((value) => new Option(value.toLocaleString("en"), value)))
    : element("input", { type: "number", min: setting.min, max: setting.max, step: setting.step, className: "form-control dark-input" });
  field.id = setting.key;
  field.value = getSettings()[setting.key];
  field.addEventListener("change", () => {
    const value = Number(field.value);
    const message = field.value === "" ? `${setting.label}: enter a value. Not saved.` : problem(setting, value);
    invalid(field, message);
    if (message) return;
    try {
      localStorage.setItem("appSettings", JSON.stringify({ ...getSettings(), [setting.key]: value }));
      status("settingsStatus", "Saved.");
    } catch (error) {
      status("settingsStatus", `Could not save: ${error.message}`, true);
    }
  });
  return field;
}

// One card per group of a trainer's settings, built from its entry.
function render() {
  const cards = [];
  for (const trainer of window.Trainers.list) {
    for (const group of new Set(trainer.settings.map((setting) => setting.group))) {
      const card = element("div", { className: "col-12 settings-card" }, [
        element("h3", { textContent: group }),
        element("div", { className: "row g-3 form-grid" }, trainer.settings.filter((setting) => setting.group === group).map((setting) =>
          element("div", { className: "col-12 col-md-6" }, [
            element("label", { className: "field-label", htmlFor: setting.key, textContent: setting.label }),
            input(setting),
          ]))),
      ]);
      card.dataset.trainer = trainer.id;
      card.hidden = trainer !== window.Trainers.selected();
      cards.push(card);
    }
  }
  $("trainerSettings").replaceChildren(...cards);
}

$("resetSettings").addEventListener("click", () => {
  localStorage.removeItem("appSettings");
  render();
  status("settingsStatus", "Default settings restored.");
});

render();

const libraryUrl = $("modelLibraryUrl");
libraryUrl.value = localStorage.getItem("modelLibraryUrl") || "";
libraryUrl.addEventListener("change", () => {
  const value = libraryUrl.value.trim();
  if (value) localStorage.setItem("modelLibraryUrl", value);
  else localStorage.removeItem("modelLibraryUrl");
  status("settingsStatus", "Saved.");
  emit("librarychanged");
});
