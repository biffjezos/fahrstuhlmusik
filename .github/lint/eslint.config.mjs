import globals from "globals";

const rules = {
  "no-undef": "error",
  "no-unused-vars": "error",
  "no-empty": "error",
  "no-shadow": "error",
  "require-await": "error",
  "no-constant-condition": "error",
  eqeqeq: "error",
};

export default [
  { files: ["frontend/*.js"], languageOptions: { ecmaVersion: 2024, sourceType: "module", globals: globals.browser }, rules },
  { files: ["frontend/trainers.js"], languageOptions: { sourceType: "script" } },
  { files: ["frontend/api.js", "frontend/upload.js"], languageOptions: { sourceType: "script", globals: globals.serviceworker } },
  { files: ["frontend/sw.js"], languageOptions: { sourceType: "script", globals: globals.serviceworker } },
];
