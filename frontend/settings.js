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
  if (!Number.isInteger(settings.sampleRate) || settings.sampleRate < 8000 || settings.sampleRate > 48000) {
    return "Target sample rate must be between 8,000 and 48,000 Hz.";
  }
  if (![512, 1024, 2048, 4096].includes(settings.fftSize)) {
    return "Choose a supported FFT size.";
  }
  if (!Number.isInteger(settings.hopSize) || settings.hopSize < 64 || settings.hopSize > settings.fftSize || settings.fftSize % settings.hopSize !== 0) {
    return "Hop size must be between 64 and the FFT size, and divide the FFT size evenly.";
  }
  if (!Number.isInteger(settings.maxFrequency) || settings.maxFrequency < 1000 || settings.maxFrequency > Math.min(20000, settings.sampleRate / 2)) {
    return "Maximum analysis frequency must be at least 1,000 Hz and no higher than the Nyquist frequency.";
  }
  if (!Number.isInteger(settings.generationSeconds) || settings.generationSeconds < 2 || settings.generationSeconds > 60) {
    return "Generation duration must be between 2 and 60 seconds.";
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
