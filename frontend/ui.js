// Small things every view uses: elements, status lines and fields that are
// saved by themselves.
export const $ = (id) => document.getElementById(id);

export function element(tag, properties = {}, children = []) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

export function button(text, onClick, className = "btn-quiet") {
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
export function invalid(field, message) {
  field.classList.toggle("is-invalid", !!message);
  const next = field.nextElementSibling;
  const note = next?.classList.contains("field-error") ? next : null;
  if (!message) note?.remove();
  else if (note) note.textContent = message;
  else field.after(element("div", { className: "field-error", role: "alert", textContent: message }));
}

// Fields marked data-save keep their value in this browser. "change" fires as
// soon as an edited field loses focus; an invalid value is not saved.
function remember() {
  for (const field of document.querySelectorAll("[data-save]")) {
    const checkbox = field.type === "checkbox";
    const stored = localStorage.getItem(storageKey(field));
    if (stored !== null) {
      if (checkbox) field.checked = stored === "true";
      else field.value = stored;
    }
    field.addEventListener("change", () => {
      invalid(field, field.checkValidity() ? "" : field.validationMessage);
      if (field.checkValidity()) localStorage.setItem(storageKey(field), checkbox ? String(field.checked) : field.value);
    });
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

remember();
