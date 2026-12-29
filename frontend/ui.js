// Small things every view uses: elements, status lines and fields that are
// saved by themselves.
export const $ = (id) => document.getElementById(id);

const BOOTSTRAP_CLASS_MAP = {
  panel: ["card"],
  "panel-kicker": ["card-title", "text-uppercase"],
  "panel-description": ["card-text", "text-body-secondary"],
  "field-label": ["form-label"],
  "inline-status": ["form-text"],
  "button-row": ["d-flex", "flex-wrap", "gap-2"],
  "row-actions": ["d-flex", "gap-2"],
  "btn-primary-custom": ["btn", "btn-primary"],
  "btn-outline-custom": ["btn", "btn-outline-secondary"],
  "btn-danger-quiet": ["btn", "btn-outline-danger"],
  "btn-delete-quiet": ["btn", "btn-outline-danger"],
  "btn-quiet": ["btn", "btn-secondary"],
  "text-link": ["link-secondary"],
  "model-list": ["list-group"],
  "model-row": ["list-group-item", "d-flex", "flex-wrap"],
  "file-list": ["list-group"],
  "small-muted": ["small", "text-body-secondary"],
  "empty-state": ["small", "text-body-secondary"],
  "field-error": ["invalid-feedback", "d-block", "text-danger"],
  notification: ["alert", "alert-danger", "d-flex", "align-items-center", "gap-2"],
  "library-context-button": ["nav-link"],
  "settings-context-button": ["nav-link"],
  "live-pill": ["badge"],
  "tag-muted": ["badge"],
  "tag-experimental": ["badge"],
  "pipeline-state": ["badge"],
  "manifest-entry-title": ["fw-semibold"],
  "pipeline-panel": ["card"],
  "pipeline-step": ["list-group-item"],
  "pipeline-index": ["badge", "text-bg-secondary"],
  "dataset-file-row": ["list-group-item"],
  "rights-note": ["alert", "alert-info"],
  "pipeline-warning": ["alert", "alert-warning"],
  "dataset-progress-overlay": ["alert", "alert-info"],
  "connection-strip": ["alert", "d-flex", "align-items-center"],
  "app-footer": ["small", "text-body-secondary"],
  "recording-edit-field": ["form-label"],
  "server-list": ["list-unstyled"],
  "server-cards": ["d-grid", "gap-3"],
  "custom-progress": ["progress"],
  "chart-readout": ["small", "text-body-secondary"],
  "chart-legend": ["small", "text-body-secondary"],
  "link-status": ["btn", "btn-link"],
  "link-details": ["card", "shadow"],
};
function applyBootstrapClasses(node) {
  const tokens = new Set(node.classList);
  const add = (...classes) => classes.forEach((name) => {
    if (!tokens.has(name)) { node.classList.add(name); tokens.add(name); }
  });
  for (const [source, classes] of Object.entries(BOOTSTRAP_CLASS_MAP)) if (tokens.has(source)) add(...classes);
  if (node.tagName === "BUTTON" && !tokens.has("btn") && !tokens.has("nav-link")) add("btn", "btn-secondary");
  if (node.tagName === "INPUT") {
    if (node.type === "checkbox" || node.type === "radio") add("form-check-input");
    else if (!["file", "hidden", "submit", "button", "reset", "image"].includes(node.type)) add("form-control");
    if (node.type === "range") {
      node.classList.remove("form-control"); tokens.delete("form-control"); add("form-range");
    }
  }
  if (node.tagName === "SELECT") add("form-select");
  if (node.tagName === "TEXTAREA") add("form-control");
  if (node.tagName === "SMALL") add("small", "text-body-secondary");
  if (node.tagName === "STRONG") add("fw-semibold");
  if (/^H[2-6]$/.test(node.tagName)) add("card-title");
  if (tokens.has("check-line")) node.querySelectorAll('input[type="checkbox"], input[type="radio"]').forEach((input) => input.classList.add("form-check-input"));
}

export function element(tag, properties = {}, children = []) {
  const node = Object.assign(document.createElement(tag), properties);
  if (tag === "button" && properties.textContent) {
    const label = properties.textContent.trim();
    if (label === "Delete" || label === "Remove") node.classList.add("btn-delete-quiet");
    else if (/^(Save|Export|Download|Stop|Cancel)/i.test(label)) node.classList.add("btn-outline-custom");
    else if (/^(Load|New |Add |Generate|Train$|Process$|Copy to |Send to )/i.test(label)) node.classList.add("btn-primary-custom");
  }
  node.append(...children);
  applyBootstrapClasses(node);
  return node;
}

export function button(text, onClick, className = "btn-primary-custom") {
  const node = element("button", { type: "button", className, textContent: text });
  node.addEventListener("click", async () => {
    node.disabled = true;
    try {
      await onClick();
    } catch (error) {
      notify(error.message);
    }
    node.disabled = false;
  });
  return node;
}

export function emptyState(message) {
  return element("div", { className: "empty-state", role: "status", textContent: message });
}

export function status(id, message, bad = false) {
  const node = $(id);
  if (!node) return;
  node.textContent = message;
  node.classList.toggle("is-error", bad);
  node.classList.toggle("text-danger", bad);
}

// For failures that have no status line of their own.
export function notify(message) {
  const host = $("notificationHost");
  if (!host) return;
  const close = element("button", { type: "button", className: "btn-quiet", textContent: "Close" });
  const note = element("div", { className: "notification", role: "alert" }, [
    element("span", { textContent: String(message) }), close,
  ]);
  close.addEventListener("click", () => note.remove());
  host.append(note);
}

const storageKey = (field) => `field.${field.id}`;

// Show why a value was not accepted, next to its field.
// The browser words its own messages in its own language; this page is English.
function inEnglish(field) {
  const wrong = field.validity;
  if (wrong.valueMissing) return "Enter a value.";
  if (wrong.patternMismatch) return "Use only letters, digits, - and _ (no spaces).";
  if (wrong.rangeUnderflow) return `Enter at least ${field.min}.`;
  if (wrong.rangeOverflow) return `Enter at most ${field.max}.`;
  if (wrong.stepMismatch) return `Enter a step of ${field.step}.`;
  if (wrong.typeMismatch) return "Enter a full address.";
  return "Enter a valid value.";
}

export function invalid(field, text) {
  const message = text && text === field.validationMessage ? inEnglish(field) : text;
  field.classList.toggle("is-invalid", !!message);
  const next = field.nextElementSibling;
  const note = next?.classList.contains("field-error") ? next : null;
  if (!message) note?.remove();
  else if (note) note.textContent = message;
  else field.after(element("div", { className: "field-error", role: "alert", textContent: message }));
}

// Keep a field's value under `key()` in this browser. "change" fires as soon as
// an edited field loses focus; an invalid value is marked and not saved.
export function keepOnChange(field, key) {
  field.addEventListener("change", () => {
    invalid(field, field.checkValidity() ? "" : field.validationMessage);
    if (field.checkValidity()) localStorage.setItem(key(), field.type === "checkbox" ? String(field.checked) : field.value);
  });
}

// Fields marked data-save keep their value by themselves.
function remember() {
  for (const field of document.querySelectorAll("[data-save]")) {
    const checkbox = field.type === "checkbox";
    const stored = localStorage.getItem(storageKey(field));
    if (stored !== null) {
      if (checkbox) field.checked = stored === "true";
      else field.value = stored;
    }
    keepOnChange(field, () => storageKey(field));
  }
}

// Offer `options` in a list, keeping the choice made last.
export function fill(select, options) {
  const wanted = select.value || localStorage.getItem(storageKey(select));
  select.replaceChildren(...options);
  const usable = [...select.options].filter((option) => !option.disabled);
  if (usable.some((option) => option.value === wanted)) select.value = wanted;
}

export function emit(name, detail) {
  document.dispatchEvent(new CustomEvent(name, { detail }));
}

export function on(name, handler) {
  document.addEventListener(name, (event) => handler(event.detail));
}

// Surface every uncaught browser exception, failed resource load, and rejected promise
// through the same notification UI used by explicit actions.
function errorText(reason) {
  if (reason instanceof Error) return reason.stack || `${reason.name}: ${reason.message}`;
  if (typeof reason === "string") return reason;
  try { return JSON.stringify(reason) ?? String(reason); }
  catch { return String(reason); }
}

window.addEventListener("error", (event) => {
  const target = event.target;
  const message = event.error
    ? errorText(event.error)
    : event.message || (target && target !== window
      ? `Failed to load ${target.src || target.href || target.tagName || "a page resource"}.`
      : "Unexpected browser error.");
  notify(message);
}, true);

window.addEventListener("unhandledrejection", (event) => {
  notify(errorText(event.reason));
});

remember();
