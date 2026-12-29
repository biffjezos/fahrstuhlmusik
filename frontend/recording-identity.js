// Stable IndexedDB identities for recordings and per-library settings.
export const FIRST_LIBRARY = "Default";

export function libraryOf(item) {
  return item.library || FIRST_LIBRARY;
}

// Keep the original key for Default records written before libraries existed.
export function itemKey(item) {
  return `item:${item.library ? `${item.library}\u0000` : ""}${item.item_id}`;
}

export function stateKey(name) {
  return name === FIRST_LIBRARY ? "current" : `current:${name}`;
}
