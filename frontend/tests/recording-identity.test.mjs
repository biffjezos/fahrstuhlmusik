import test from "node:test";
import assert from "node:assert/strict";
import { FIRST_LIBRARY, itemKey, libraryOf, stateKey } from "../recording-identity.js";

test("legacy recordings remain addressable in the Default library", () => {
  const item = { item_id: "same-recording" };
  assert.equal(libraryOf(item), FIRST_LIBRARY);
  assert.equal(itemKey(item), "item:same-recording");
});

test("identical recording IDs in different libraries have distinct keys", () => {
  const a = { library: "A", item_id: "same-recording" };
  const b = { library: "B", item_id: "same-recording" };
  assert.notEqual(itemKey(a), itemKey(b));
  assert.equal(itemKey(a), "item:A\u0000same-recording");
  assert.equal(itemKey(b), "item:B\u0000same-recording");
});

test("each library has independent dataset settings", () => {
  assert.equal(stateKey(FIRST_LIBRARY), "current");
  assert.equal(stateKey("A"), "current:A");
  assert.notEqual(stateKey("A"), stateKey("B"));
});
