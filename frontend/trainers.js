// Every trainer and its own properties. A new trainer adds an entry here and
// marks what belongs to it in the pages with data-trainer="<id>"; the app then
// shows and saves only what the selected trainer has.
window.Trainers = (() => {
  const list = [
    { id: "full_song", name: "Full-Song Transformer", settings: [], check: () => "" },
    {
      id: "spectral_analysis",
      name: "Spectral Analysis",
      settings: [
        { group: "Training", key: "batchSize", label: "Frames per training request", value: 128, min: 2, max: 50000, step: 1 },
        { group: "Training", key: "sampleRate", label: "Sample rate (Hz)", value: 22050, options: [22050] },
        { group: "Training", key: "fftSize", label: "FFT size", value: 1024, options: [512, 1024, 2048, 4096] },
        { group: "Training", key: "hopSize", label: "Hop size (samples)", value: 256, min: 64, max: 2048, step: 1, help: "One quarter of the FFT size." },
        { group: "Training", key: "maxFrequency", label: "Maximum analysis frequency (Hz)", value: 4000, min: 1000, max: 11025, step: 1 },
        { group: "Generation", key: "generationSeconds", label: "Duration (seconds)", value: 12, min: 2, max: 600, step: 1 },
        { group: "Generation", key: "temperature", label: "Variation / temperature", value: 0.8, min: 0.1, max: 2, step: 0.1 },
      ],
      check: (values) => values.hopSize === values.fftSize / 4 ? "" : "The hop size must be one quarter of the FFT size.",
    },
  ];
  const byId = (id) => list.find((trainer) => trainer.id === id) || list[0];
  const selected = () => byId(sessionStorage.getItem("trainer"));
  const defaults = () => Object.fromEntries(list.flatMap((t) => t.settings.map((s) => [s.key, s.value])));

  // Show what belongs to the selected trainer and hide the rest.
  function show() {
    const id = selected().id;
    for (const node of document.querySelectorAll("[data-trainer]")) node.hidden = node.dataset.trainer !== id;
    for (const input of document.querySelectorAll("input[type=hidden].trainer-value")) input.value = id;
  }

  for (const select of document.querySelectorAll("select.trainer-choice")) {
    select.replaceChildren(...list.map((t) => new Option(t.name, t.id)));
    select.value = selected().id;
    select.addEventListener("change", () => {
      sessionStorage.setItem("trainer", select.value);
      show();
      document.dispatchEvent(new Event("trainerchange"));
    });
  }
  show();
  return { list, selected, defaults };
})();
