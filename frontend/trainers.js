// Every trainer and its own properties. A new trainer adds an entry here and
// marks what belongs to it in the pages with data-trainer="<id>"; the app then
// shows and saves only what the selected trainer has.
window.Trainers = (() => {
  // Each size of a Transformer and the Train field that holds it.
  const shape = {
    layers: "modelLayers",
    hidden_size: "modelHidden",
    attention_heads: "modelHeads",
    feed_forward_size: "modelFeedForward",
    context_frames: "modelContext",
    chunk_frames: "modelChunk",
    memory_tokens: "modelMemory",
  };
  const list = [
    {
      id: "transformer",
      name: "Transformer",
      settings: [],
      shape,
      // The Train fields that say which model this is and how large.
      fields: ({ model_id, training }) => ({
        transformerModelId: model_id,
        ...Object.fromEntries(Object.entries(shape).map(([size, field]) => [field, training[size]])),
      }),
    },
    {
      id: "spectral",
      name: "Spectral model",
      fields: ({ model_id, training }) => ({ spectralModelId: model_id, fftSize: training.fft_size }),
      settings: [
        { group: "Training", key: "batchSize", label: "Frames per training request", value: 128, min: 2, max: 50000, step: 1 },
        { group: "Training", key: "sampleRate", label: "Sample rate (Hz)", value: 22050, options: [22050] },
        { group: "Training", key: "fftSize", label: "FFT size", value: 1024, options: [512, 1024, 2048, 4096] },
      ],
    },
  ];
  const byId = (id) => list.find((trainer) => trainer.id === id) || list[0];
  const selected = () => byId(localStorage.getItem("trainer"));
  const defaults = () => Object.fromEntries(list.flatMap((t) => t.settings.map((s) => [s.key, s.value])));

  // Show what belongs to the selected trainer and hide the rest.
  function show() {
    const id = selected().id;
    for (const node of document.querySelectorAll("[data-trainer]")) node.hidden = node.dataset.trainer !== id;
  }

  for (const select of document.querySelectorAll("select.trainer-choice")) {
    select.replaceChildren(...list.map((t) => new Option(t.name, t.id)));
    select.value = selected().id;
    select.addEventListener("change", () => {
      localStorage.setItem("trainer", select.value);
      show();
      document.dispatchEvent(new Event("trainerchange"));
    });
  }
  show();
  return { list, selected, defaults };
})();
