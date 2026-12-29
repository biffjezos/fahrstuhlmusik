// The selected trainer's settings and the address of the model library. Each is
// saved as soon as its field loses focus.
import { $, element, emit, invalid, on, status } from "./ui.js?v=dev";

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
  const contexts = [];
  for (const trainer of window.Trainers.list) {
    for (const group of new Set(trainer.settings.map((setting) => setting.group))) {
      const card = element("div", { className: "panel" }, [
        element("h3", { textContent: group }),
        element("div", { className: "form-grid" }, trainer.settings.filter((setting) => setting.group === group).map((setting) =>
          element("div", {}, [
            element("label", { className: "field-label", htmlFor: setting.key, textContent: setting.label }),
            input(setting),
          ]))),
      ]);
      const context = trainer.id + "-" + contexts.length;
      card.dataset.settingsContext = context;
      card.dataset.trainer = trainer.id;
      card.hidden = trainer !== window.Trainers.selected();
      contexts.push({ id: context, label: group, trainer: trainer.id });
      cards.push(card);
    }
  }
  $("trainerSettings").replaceChildren(...cards);
  const buttons = contexts.map(({ id, label, trainer }) => {
    const icons = { "Model": "cpu", "Transformer": "cpu", "Training": "sliders", "Generation": "soundwave", "Audio": "music-note", "Processing": "gear", "Published models": "cloud-arrow-down" };
    const icon = icons[label] || "sliders";
    const choice = element("button", { type: "button", className: "btn-outline-custom settings-context-button", innerHTML: `<i class="bi bi-${icon}" aria-hidden="true"></i><span class="context-label">${label}</span>`, title: label, "aria-label": label });
    choice.dataset.settingsTarget = id;
    choice.hidden = trainer !== window.Trainers.selected().id;
    return choice;
  });
  const publishedChoice = element("button", { type: "button", className: "btn-outline-custom settings-context-button", innerHTML: '<i class="bi bi-cloud-arrow-down" aria-hidden="true"></i><span class="context-label">Published models</span>', title: "Published models", "aria-label": "Published models" });
  publishedChoice.dataset.settingsTarget = "published-models";
  buttons.push(publishedChoice);
  $("settingsContextSwitch").replaceChildren(...buttons);
  for (const choice of buttons) choice.addEventListener("click", () => {
    const selected = choice.dataset.settingsTarget;
    for (const card of document.querySelectorAll("[data-settings-context]")) {
      const body = card.querySelector(".panel-body");
      if (!body) continue;
      const expanded = card.dataset.settingsContext === selected;
      body.hidden = !expanded;
      card.classList.toggle("is-collapsed", !expanded);
      const toggle = card.querySelector(".panel-collapse-toggle");
      if (toggle) {
        toggle.setAttribute("aria-expanded", String(expanded));
        toggle.setAttribute("aria-label", expanded ? "Collapse card" : "Expand card");
        toggle.innerHTML = expanded ? '<i class="bi bi-chevron-down" aria-hidden="true"></i>' : '<i class="bi bi-chevron-right" aria-hidden="true"></i>';
      }
    }
    for (const button of buttons) button.setAttribute("aria-pressed", String(button === choice));
  });
  emit("settingscontextsrendered");
}

$("resetSettings").addEventListener("click", () => {
  localStorage.removeItem("appSettings");
  render();
  status("settingsStatus", "Default settings restored.");
});

on("trainerchange", render);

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
