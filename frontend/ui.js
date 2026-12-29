// Small things every view uses: elements, status lines and fields that are
// saved by themselves.
export const $ = (id) => document.getElementById(id);

export function element(tag, properties = {}, children = []) {
  const node = Object.assign(document.createElement(tag), properties);
  if (tag === "button" && properties.textContent) {
    const label = properties.textContent.trim();
    if (label === "Delete" || label === "Remove") node.className = "btn-delete-quiet";
    else if (/^(Save|Export|Download|Stop|Cancel)/i.test(label)) node.className = "btn-outline-custom";
    else if (/^(Load|New |Add |Generate|Train$|Process$|Copy to |Send to )/i.test(label)) node.className = "btn-primary-custom";
  }
  node.append(...children);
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
