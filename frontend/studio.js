import initDatasetWasm, { encode_wav } from "./pkg/audio_preprocessor.js";

const studio$ = (id) => document.getElementById(id);
let studioManifest = null;
let tokenizationReport = null;
let activeFullSongJob = null;
let convertedDatasetItems = [];
let datasetWasmReady = false;
let datasetSplitSeed = "";

function studioConnection() {
  const base = (sessionStorage.getItem("backendUrl") || "").replace(/\/+$/, "");
  const token = sessionStorage.getItem("backendToken") || "";
  if (!base) throw new Error("Add your backend URL in Settings first.");
  return { base, token };
}
async function studioRequest(path, options = {}) {
  const { base, token } = studioConnection();
  const headers = new Headers(options.headers || {});
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (options.json !== undefined) {
    headers.set("Content-Type", "application/json");
    options.body = JSON.stringify(options.json);
    delete options.json;
  }
  const response = await fetch(`${base}${path}`, { ...options, headers });
  if (!response.ok) {
    const raw = await response.text();
    let message = raw;
    try { const parsed = JSON.parse(raw); message = parsed?.error?.message || parsed?.message || raw; } catch {}
    throw new Error(`${response.status} ${response.statusText}: ${message || "Request failed"}`);
  }
  if (response.status === 204) return null;
  const type = response.headers.get("content-type") || "";
  return type.includes("application/json") ? response.json() : response;
}
function studioStatus(id, message, bad = false) {
  const el = studio$(id); if (!el) return;
  el.textContent = message;
  el.style.color = bad ? "#ff9b80" : "";
}
function safeDatasetId() {
  const value = studioManifest?.dataset_id || studio$("fullSongDatasetId")?.value.trim();
  if (!value) throw new Error("Select training files and create a dataset first.");
  return value;
}
function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return "—";
  const units = ["B","KB","MB","GB"]; let value = bytes, index = 0;
  while (value >= 1024 && index < units.length - 1) { value /= 1024; index++; }
  return `${value.toFixed(index ? 1 : 0)} ${units[index]}`;
}
function safeItemId(filename, index) {
  const stem = filename.replace(/\.[^.]+$/, "");
  const slug = stem.normalize("NFKD").replace(/[^a-zA-Z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 80);
  return `${slug || "audio"}-${index + 1}`;
}
async function ensureDatasetWasm() {
  if (!datasetWasmReady) {
    await initDatasetWasm();
    datasetWasmReady = true;
  }
}
function wavFromAudioBuffer(buffer) {
  const channels = buffer.numberOfChannels > 1 ? 2 : 1;
  const frames = buffer.length;
  const source = Array.from({length: buffer.numberOfChannels}, (_, i) => buffer.getChannelData(i));
  const interleaved = new Float32Array(frames * channels);
  let offset = 0;
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < channels; c++) {
      let sample;
      if (channels === 1) {
        sample = source.reduce((sum, channel) => sum + channel[i] / source.length, 0);
      } else if (source.length === 2) {
        sample = source[c][i];
      } else {
        const group = source.filter((_, channelIndex) => channelIndex % 2 === c);
        sample = group.reduce((sum, channel) => sum + channel[i] / group.length, 0);
      }
      interleaved[offset++] = sample;
    }
  }
  const wavBytes = encode_wav(interleaved, buffer.sampleRate, channels);
  if (!wavBytes || wavBytes.length < 44) throw new Error("WASM audio conversion returned an invalid WAV file.");
  return new Blob([wavBytes], {type:"audio/wav"});
}
async function sha256(blob) {
  const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return [...new Uint8Array(digest)].map(x => x.toString(16).padStart(2, "0")).join("");
}
async function sha256Text(value) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return [...new Uint8Array(digest)].map(x => x.toString(16).padStart(2, "0")).join("");
}
async function assignInitialSplits(items, seed) {
  const groups = new Map();
  for (const item of items) {
    item.metadata ||= {};
    const artistId = String(item.metadata.artist_id || "").trim().toLowerCase();
    const key = artistId ? `artist:${artistId}` : `audio:${String(item.audio_sha256 || "").toLowerCase()}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(item);
  }
  if (groups.size < 3) throw new Error("The Full-Song dataset needs at least three independent artist/audio groups to create train, validation and test splits. Add recordings from more artists, or edit artist_id values only when they genuinely represent independent sources.");
  const ordered = await Promise.all([...groups.entries()].map(async ([key, group]) => ({
    key, group, orderHash: await sha256Text(`${seed}${key}`)
  })));
  ordered.sort((a,b) => {
    const sizeOrder = b.group.length - a.group.length;
    if (sizeOrder) return sizeOrder;
    return a.orderHash < b.orderHash ? -1 : a.orderHash > b.orderHash ? 1 : 0;
  });
  const targets = [0.8, 0.1, 0.1].map(ratio => items.length * ratio);
  const counts = [0, 0, 0];
  const splitNames = ["train", "validation", "test"];
  ordered.forEach(({group}, index) => {
    let targetIndex = index;
    if (index >= 3) {
      targetIndex = 0;
      for (let candidate = 1; candidate < 3; candidate++) {
        const deficit = targets[candidate] - counts[candidate];
        const selectedDeficit = targets[targetIndex] - counts[targetIndex];
        if (deficit > selectedDeficit) targetIndex = candidate;
      }
    }
    for (const item of group) item.split = splitNames[targetIndex];
    counts[targetIndex] += group.length;
  });
}
function renderConvertedFiles() {
  const host = studio$("datasetFileList");
  if (!host) return;
  host.replaceChildren();
  for (const item of convertedDatasetItems) {
    const row = document.createElement("div");
    row.className = "d-flex flex-wrap justify-content-between align-items-center gap-2 py-2 border-bottom";
    const details = document.createElement("div");
    const name = document.createElement("strong"); name.textContent = item.original_filename;
    const meta = document.createElement("div"); meta.className = "small-muted";
    const artist = item.metadata?.artist_name || "Artist not identified";
    const title = item.metadata?.track_name || item.original_filename.replace(/\\.[^.]+$/, "");
    meta.textContent = `${artist} · ${title} · ${item.duration_seconds.toFixed(1)} sec · ${item.sample_rate} Hz · ${item.channels} ch · ${formatBytes(item.wav.size)} WAV`;
    details.append(name, meta);
    const status = document.createElement("span"); status.className = "tag-muted";
    status.textContent = item.was_video ? "VIDEO → AUDIO → WAV" : "AUDIO → WAV";
    const remove = document.createElement("button");
    remove.type = "button"; remove.className = "btn-quiet"; remove.textContent = "Remove";
    remove.addEventListener("click", () => {
      convertedDatasetItems = convertedDatasetItems.filter(entry => entry.item_id !== item.item_id);
      studioManifest = null; tokenizationReport = null;
      try { const manifest = JSON.parse(studio$("datasetManifestEditor").value || "{}"); manifest.items = (manifest.items || []).filter(entry => entry.item_id !== item.item_id); studio$("datasetManifestEditor").value = JSON.stringify(manifest, null, 2); } catch {}
      renderConvertedFiles();
      studioStatus("datasetStatus", `${convertedDatasetItems.length} file(s) remaining. Validate the updated manifest before upload.`);
    });
    row.append(details, status, remove); host.appendChild(row);
  }
}
studio$("datasetAudioFiles")?.addEventListener("change", async (event) => {
  const input = event.target;
  const files = [...(input.files || [])];
  // Clear only the native picker value so the same file can be selected again.
  // Keep the in-memory WAVs and manifest: this control is an append operation.
  input.value = "";
  if (!files.length) return;

  let existingManifest = {};
  try {
    existingManifest = JSON.parse(studio$("datasetManifestEditor")?.value || "{}");
  } catch {
    studioStatus("datasetStatus", "The current manifest contains invalid JSON. Fix it before adding more files.", true);
    return;
  }
  const previousCount = convertedDatasetItems.length;
  const existingKeys = new Set(convertedDatasetItems.map(item =>
    item.source_key || `${item.original_filename}:${item.wav?.size || 0}`
  ));
  let context;
  const decodeErrors = [];
  try {
    context = new AudioContext();
    await ensureDatasetWasm();
    for (let index = 0; index < files.length; index++) {
      const file = files[index];
      const sourceKey = `${file.name}:${file.size}:${file.lastModified}`;
      if (existingKeys.has(sourceKey) || convertedDatasetItems.some(item => item.original_filename === file.name && !item.source_key)) {
        continue;
      }
      studioStatus("datasetStatus", `Decoding ${file.name} locally (${index + 1}/${files.length})…`);
      try {
        const decoded = await context.decodeAudioData(await file.arrayBuffer());
        const wav = wavFromAudioBuffer(decoded);
        const usedIds = new Set(convertedDatasetItems.map(item => item.item_id));
        let itemIndex = convertedDatasetItems.length;
        let itemId = safeItemId(file.name, itemIndex);
        while (usedIds.has(itemId)) itemId = safeItemId(file.name, ++itemIndex);
        const stem = file.name.replace(/\.[^.]+$/, "");
        const artistTitle = stem.split(" - ");
        const artist = artistTitle.length > 1 ? artistTitle[0].trim() : "";
        const parsedArtistId = artist ? artist.toLowerCase().replace(/[^a-z0-9]+/g,"-").replace(/^-+|-+$/g,"") : "";
        const metadata = { source_filename:file.name, artist_id:parsedArtistId || "unknown-artist" };
        if (artist) metadata.artist_name = artist;
        if (artistTitle.length > 1) metadata.track_name = artistTitle.slice(1).join(" - ").trim();
        convertedDatasetItems.push({
          item_id:itemId, original_filename:file.name, source_key:sourceKey,
          was_video:/\.(mp4|m4v|mp4v)$/i.test(file.name),
          wav, duration_seconds:decoded.duration, duration_ms:Math.max(1, Math.round(decoded.duration * 1000)),
          sample_rate:decoded.sampleRate, channels:Math.min(2, decoded.numberOfChannels), metadata
        });
        existingKeys.add(sourceKey);
      } catch (error) {
        decodeErrors.push(`${file.name}: ${error.message}`);
      }
    }

    if (!convertedDatasetItems.length) {
      studioStatus("datasetStatus", `No audio files are loaded yet. ${decodeErrors.join("; ")}`, true);
      return;
    }

    const datasetId = existingManifest.dataset_id || studio$("fullSongDatasetId").value.trim() || `dataset-${crypto.randomUUID()}`;
    studio$("fullSongDatasetId").value = datasetId;
    datasetSplitSeed = datasetId;
    let splitWarning = "";
    try {
      await assignInitialSplits(convertedDatasetItems, datasetId);
    } catch (error) {
      splitWarning = error.message;
      for (const item of convertedDatasetItems) if (!item.split) item.split = "train";
    }

    renderConvertedFiles();
    const rights = studio$("datasetRightsBasis").value.trim();
    const previousEntries = new Map((existingManifest.items || []).map(item => [item.item_id, item]));
    const manifest = {
      ...existingManifest,
      manifest_version: existingManifest.manifest_version || 1,
      dataset_id:datasetId,
      description:existingManifest.description || studio$("datasetDescription").value.trim() || "User-imported music training dataset",
      items:convertedDatasetItems.map(item => ({
        ...(previousEntries.get(item.item_id) || {}),
        item_id:item.item_id, audio_sha256:previousEntries.get(item.item_id)?.audio_sha256 || "0".repeat(64),
        duration_ms:item.duration_ms, sample_rate:item.sample_rate, channels:item.channels,
        split:item.split || previousEntries.get(item.item_id)?.split || "train",
        provenance:previousEntries.get(item.item_id)?.provenance || `Imported locally from ${item.original_filename}`,
        rights_basis:previousEntries.get(item.item_id)?.rights_basis || rights,
        metadata:{ ...item.metadata, ...(previousEntries.get(item.item_id)?.metadata || {}) }
      }))
    };
    studio$("datasetManifestEditor").value = JSON.stringify(manifest, null, 2);
    studioManifest = null;
    tokenizationReport = null;
    const added = convertedDatasetItems.length - previousCount;
    const issueText = decodeErrors.length ? ` Some files could not be decoded: ${decodeErrors.join("; ")}.` : "";
    studioStatus("datasetStatus", `Added ${added} file(s); ${convertedDatasetItems.length} total. Existing audio and manifest entries were preserved. Review metadata and rights, then validate and upload.${splitWarning ? " Split setup needs attention: " + splitWarning : ""}${issueText}`, decodeErrors.length > 0);
    if (studio$("dashboardDatasetCount")) studio$("dashboardDatasetCount").textContent = `${convertedDatasetItems.length} files`;
    if (studio$("workflowDatasetInfo")) studio$("workflowDatasetInfo").textContent = `${convertedDatasetItems.length} file(s) loaded · ${splitWarning ? "split review needed" : "metadata ready"}.`;
    studioStatus("pipelineStatus", "The manifest is generated automatically in the editor. Review it before sending audio to the GPU server.");
  } catch (error) {
    // A failed new file must never discard files that were already decoded.
    renderConvertedFiles();
    studioStatus("datasetStatus", `Could not add the selected files: ${error.message}. Previously loaded audio and manifest entries were kept.`, true);
  } finally {
    if (context && context.state !== "closed") await context.close();
  }
});
async function uploadAudioChunked(datasetId, item, blob, fileIndex, totalFiles) {
  const itemPath = `/datasets/${encodeURIComponent(datasetId)}/items/${encodeURIComponent(item.item_id)}`;
  const session = await studioRequest(`${itemPath}/uploads`, {method:"POST"});
  if (blob.size > session.max_bytes) throw new Error(`${item.item_id} exceeds the server's ${formatBytes(session.max_bytes)} per-file upload limit.`);
  let offset = session.offset || 0;
  while (offset < blob.size) {
    const end = Math.min(offset + session.chunk_size, blob.size);
    const chunk = blob.slice(offset, end);
    const headers = new Headers({"Content-Type":"application/octet-stream","Upload-Offset":String(offset)});
    const progress = await studioRequest(`${itemPath}/uploads/${encodeURIComponent(session.upload_id)}/chunks`, {method:"PUT",headers,body:chunk});
    offset = progress.offset;
    const confirmed = await studioRequest(`${itemPath}/uploads/${encodeURIComponent(session.upload_id)}`);
    if (confirmed.offset !== offset) throw new Error(`Upload offset verification failed for ${item.item_id}.`);
    studioStatus("datasetUploadStatus", `Uploading file ${fileIndex + 1}/${totalFiles} · ${item.item_id} · ${formatBytes(offset)} / ${formatBytes(blob.size)}…`);
  }
  await studioRequest(`${itemPath}/uploads/${encodeURIComponent(session.upload_id)}/complete`, {method:"POST"});
}
studio$("prepareDataset")?.addEventListener("click", async () => {
  try {
    if (!convertedDatasetItems.length) throw new Error("Select one or more audio/video files first.");
    if (!studio$("datasetRightsConfirmed").checked) throw new Error("Confirm that you have permission to use these recordings for model training.");
    let manifest;
    try { manifest = JSON.parse(studio$("datasetManifestEditor").value); }
    catch (error) { throw new Error(`The generated manifest JSON has an error: ${error.message}`); }
    if (!manifest || !Array.isArray(manifest.items)) throw new Error("Manifest must contain an items array.");
    const rightsDefault = studio$("datasetRightsBasis").value.trim();
    for (const item of manifest.items) {
      if (!item.rights_basis?.trim()) item.rights_basis = rightsDefault;
      if (!item.provenance?.trim()) item.provenance = `Imported locally: ${item.item_id}`;
      const source = convertedDatasetItems.find(entry => entry.item_id === item.item_id);
      if (!source) throw new Error(`Manifest item ${item.item_id} has no matching loaded audio file.`);
      item.audio_sha256 = await sha256(source.wav);
      item.duration_ms = source.duration_ms;
      item.sample_rate = source.sample_rate;
      item.channels = source.channels;
    }
    if (manifest.items.length !== convertedDatasetItems.length) throw new Error("The manifest must contain exactly one entry for each loaded file.");
    const autoSplits = studio$("datasetAutoSplits").checked;
    if (autoSplits) await assignInitialSplits(manifest.items, manifest.dataset_id);
    studioManifest = manifest;
    studio$("fullSongDatasetId").value = manifest.dataset_id;
    studio$("datasetManifestEditor").value = JSON.stringify(manifest, null, 2);
    studioStatus("datasetStatus", "Validating the automatically generated manifest…");
    const validation = await studioRequest("/datasets/validate", {method:"POST",json:manifest});
    if (autoSplits) {
      const splitReport = await studioRequest(`/datasets/${encodeURIComponent(manifest.dataset_id)}/splits/assign`, {method:"POST",json:{seed:manifest.dataset_id,train_ratio:0.8,validation_ratio:0.1,test_ratio:0.1}});
      studioStatus("datasetStatus", `Manifest valid · ${validation.item_count} files · splits assigned on server: train ${splitReport.splits.train} / validation ${splitReport.splits.validation} / test ${splitReport.splits.test}. Uploading converted audio…`);
    } else {
      studioStatus("datasetStatus", `Manifest valid · ${validation.item_count} files · train ${validation.splits.train} / validation ${validation.splits.validation} / test ${validation.splits.test}. Uploading converted audio…`);
    }
    const filenameItems = manifest.items.filter(item => String(item.metadata?.source_filename || "").includes(" - ")).map(item => ({item_id:item.item_id,filename:item.metadata.source_filename,kind:"track"}));
    if (filenameItems.length) {
      await studioRequest(`/datasets/${encodeURIComponent(manifest.dataset_id)}/metadata/parse-filenames`, {method:"POST",json:{items:filenameItems}});
    }
    let uploaded = 0;
    for (const item of manifest.items) {
      const source = convertedDatasetItems.find(entry => entry.item_id === item.item_id);
      await uploadAudioChunked(manifest.dataset_id, item, source.wav, uploaded, manifest.items.length);
      uploaded++;
    }
    studioStatus("datasetUploadStatus", `All ${uploaded} audio files uploaded and SHA-256 verified.`);
    studioStatus("datasetStatus", "Dataset created and audio uploaded. Next run EnCodec tokenization.");
    studioStatus("pipelineStatus", "Dataset is ingested. Run EnCodec tokenization, pack training examples, initialize a model, then start training.");
  } catch (error) {
    studioStatus("datasetStatus", error.message, true);
  }
});
studio$("refreshDataset")?.addEventListener("click", async () => {
  try {
    const id = safeDatasetId();
    const result = await studioRequest(`/datasets/${encodeURIComponent(id)}/status`);
    studioStatus("datasetStatus", JSON.stringify(result, null, 2));
  } catch (error) { studioStatus("datasetStatus", error.message, true); }
});

studio$("tokenizeDataset")?.addEventListener("click", async () => {
  try {
    const id = safeDatasetId();
    studioStatus("pipelineStatus", "Running EnCodec tokenization. This can take some time on large datasets…");
    tokenizationReport = await studioRequest(`/datasets/${encodeURIComponent(id)}/codec-tokens/prepare`, {method:"POST"});
    const count = tokenizationReport.items?.length || 0;
    studioStatus("pipelineStatus", `Tokenization complete · ${count} item(s) · ${tokenizationReport.total_token_frames?.toLocaleString() || "—"} token frames · ${tokenizationReport.total_tokenization_wall_seconds?.toFixed?.(1) || "—"} sec. Now pack the training examples.`);
  } catch (error) { studioStatus("pipelineStatus", error.message, true); }
});

studio$("prepareCodecExamples")?.addEventListener("click", async () => {
  try {
    const id = safeDatasetId();
    if (!tokenizationReport?.items?.length) throw new Error("Run EnCodec tokenization first.");
    const items = tokenizationReport.items.map(item => ({
      item_id:item.item_id, source_sha256:item.source_sha256,
      token_sha256:item.token_sha256, token_object_key:item.token_object_key
    }));
    const result = await studioRequest(`/datasets/${encodeURIComponent(id)}/codec-training-examples/prepare`, {method:"POST",json:{items}});
    studioStatus("pipelineStatus", `Training examples packed · ${result.example_count} examples · ${result.frame_count?.toLocaleString?.() || "—"} frames. Dataset is ready for Full-Song training.`);
  } catch (error) { studioStatus("pipelineStatus", error.message, true); }
});

studio$("evaluateDatasetCodec")?.addEventListener("click", async () => {
  try {
    const id = safeDatasetId();
    studioStatus("pipelineStatus", "Running the codec evaluation on the GPU backend…");
    const report = await studioRequest(`/datasets/${encodeURIComponent(id)}/codec-evaluation/run`);
    studioStatus("pipelineStatus", `Codec evaluation complete · ${JSON.stringify(report)}`);
  } catch (error) { studioStatus("pipelineStatus", error.message, true); }
});

studio$("initializeFullSong")?.addEventListener("click", async () => {
  const button = studio$("initializeFullSong"); button.disabled = true;
  studioStatus("fullSongStatus", "Initializing Full-Song model…");
  try {
    const modelId = studio$("fullSongModelId").value.trim();
    const seed = Number(studio$("fullSongSeed").value);
    if (!modelId || !/^[a-zA-Z0-9_-]{1,96}$/.test(modelId)) throw new Error("Model ID must use 1–96 letters, digits, hyphens, or underscores.");
    if (!Number.isSafeInteger(seed) || seed < 0) throw new Error("Seed must be a non-negative integer.");
    const result = await studioRequest("/models/full-song/initialize", {method:"POST",json:{model_id:modelId,seed}});
    studioStatus("fullSongStatus", `Initialized ${modelId} · ${Number(result?.manifest?.parameter_count || result?.parameter_count || 0).toLocaleString()} parameters · artifact ready.`);
  } catch (error) { studioStatus("fullSongStatus", error.message, true); }
  finally { button.disabled = false; }
});


studio$("validateFullSongArtifact")?.addEventListener("click", async () => {
  try {
    const modelId=studio$("fullSongModelId").value.trim();
    if(!modelId) throw new Error("Enter a Full-Song model ID.");
    const result=await studioRequest(`/models/full-song/${encodeURIComponent(modelId)}/artifact`);
    studioStatus("fullSongStatus",`Artifact valid · ${result.model_id || modelId} · ${result.parameter_count?.toLocaleString?.() || "parameter count recorded"} parameters.`);
  } catch(error) { studioStatus("fullSongStatus",error.message,true); }
});
studio$("importFullSongArtifact")?.addEventListener("click", async () => {
  const button=studio$("importFullSongArtifact"); button.disabled=true;
  try {
    const modelId=studio$("fullSongModelId").value.trim();
    const file=studio$("fullSongArtifactFile").files?.[0];
    if(!modelId || !/^[a-zA-Z0-9_-]{1,96}$/.test(modelId)) throw new Error("Enter a valid Full-Song model ID first.");
    if(!file) throw new Error("Choose a .safetensors artifact to import.");
    const {base,token}=studioConnection();
    const headers=new Headers({"Content-Type":"application/octet-stream"});
    if(token) headers.set("Authorization",`Bearer ${token}`);
    const response=await fetch(`${base}/models/full-song/import/${encodeURIComponent(modelId)}`,{method:"POST",headers,body:file});
    if(!response.ok) { const message=await response.text(); throw new Error(`Artifact import failed: ${response.status} ${message}`); }
    const result=await response.json();
    studioStatus("fullSongStatus",`Imported and validated ${modelId} · ${Number(result?.manifest?.parameter_count || result?.parameter_count || 0).toLocaleString()} parameters.`);
  } catch(error) { studioStatus("fullSongStatus",error.message,true); }
  finally { button.disabled=false; }
});

function renderFullSongJob(job) {
  activeFullSongJob = job.job_id || activeFullSongJob;
  const metrics = studio$("fullSongJobMetrics");
  const values = [
    ["STATE", job.state || "—"],
    ["STEP", job.global_step ?? job.step ?? "—"],
    ["LOSS", typeof job.loss === "number" ? job.loss.toFixed(5) : (job.train_loss ?? "—")]
  ];
  metrics.replaceChildren(...values.map(([label,value]) => {
    const node=document.createElement("div"), small=document.createElement("small"), strong=document.createElement("strong");
    small.textContent=label; strong.textContent=String(value); node.append(small,strong); return node;
  }));
  studio$("cancelFullSongTraining").disabled = ["completed","failed","cancelled"].includes(job.state);
  const downloadButton = studio$("downloadFullSongRevision");
  if (downloadButton) downloadButton.disabled = job.state !== "completed";
  studioStatus("fullSongStatus", `Job ${job.job_id || activeFullSongJob || ""} · ${job.state || "status unavailable"}${job.message ? " · "+job.message : ""}`);
}
let fullSongPollTimer = null;
async function refreshFullSongJob() {
  const jobId = studio$("fullSongJobId").value.trim() || activeFullSongJob;
  if (!jobId) throw new Error("Enter or start a Full-Song job ID first.");
  const job = await studioRequest(`/models/full-song/training-jobs/${encodeURIComponent(jobId)}`);
  renderFullSongJob(job); return job;
}
async function pollFullSongJob() {
  try {
    const job = await refreshFullSongJob();
    if (["completed","failed","cancelled"].includes(job.state)) {
      if (fullSongPollTimer) clearTimeout(fullSongPollTimer);
      fullSongPollTimer = null;
      return;
    }
    fullSongPollTimer = setTimeout(pollFullSongJob, 2500);
  } catch (error) {
    studioStatus("fullSongStatus", `Job status polling paused: ${error.message}`, true);
    fullSongPollTimer = null;
  }
}
studio$("refreshFullSongJob")?.addEventListener("click", async () => {
  try { await refreshFullSongJob(); } catch(error) { studioStatus("fullSongStatus", error.message, true); }
});
studio$("startFullSongTraining")?.addEventListener("click", async () => {
  const button=studio$("startFullSongTraining"); button.disabled=true;
  try {
    const modelId=studio$("fullSongModelId").value.trim(), datasetId=safeDatasetId();
    const epochs=Number(studio$("fullSongEpochs").value), learningRate=Number(studio$("fullSongLearningRate").value);
    if(!modelId) throw new Error("Initialize a Full-Song model first.");
    if(!Number.isInteger(epochs)||epochs<1||epochs>100) throw new Error("Epochs must be between 1 and 100.");
    if(!Number.isFinite(learningRate)||learningRate<1e-7||learningRate>1e-2) throw new Error("Learning rate must be between 1e-7 and 1e-2.");
    const jobId=studio$("fullSongJobId").value.trim() || undefined;
    const resume=studio$("resumeFullSong").checked;
    const started=await studioRequest("/models/full-song/train",{method:"POST",json:{model_id:modelId,dataset_id:datasetId,epochs,learning_rate:learningRate,resume,job_id:jobId}});
    activeFullSongJob=started.job_id || jobId;
    if(activeFullSongJob) studio$("fullSongJobId").value=activeFullSongJob;
    studioStatus("fullSongStatus",`Training job accepted · ${activeFullSongJob || "job ID pending"}.`);
    await refreshFullSongJob();
    if (fullSongPollTimer) clearTimeout(fullSongPollTimer);
    fullSongPollTimer = setTimeout(pollFullSongJob, 2500);
  } catch(error) { studioStatus("fullSongStatus",error.message,true); }
  finally { button.disabled=false; }
});
studio$("downloadFullSongRevision")?.addEventListener("click", async () => {
  const button=studio$("downloadFullSongRevision"); button.disabled=true;
  try {
    const modelId=studio$("fullSongModelId").value.trim();
    const jobId=studio$("fullSongJobId").value.trim() || activeFullSongJob;
    if(!modelId || !jobId) throw new Error("Enter the model ID and completed training job ID.");
    const {base,token}=studioConnection();
    const headers=new Headers(); if(token) headers.set("Authorization",`Bearer ${token}`);
    const response=await fetch(`${base}/models/full-song/${encodeURIComponent(modelId)}/revisions/${encodeURIComponent(jobId)}/artifact`,{headers});
    if(!response.ok) throw new Error(`Model download failed: ${response.status} ${await response.text()}`);
    const blob=await response.blob();
    const url=URL.createObjectURL(blob), link=document.createElement("a");
    link.href=url; link.download=`${modelId}-${jobId}.safetensors`;
    document.body.append(link); link.click(); link.remove(); setTimeout(()=>URL.revokeObjectURL(url),30000);
    studioStatus("fullSongStatus",`Downloaded trained model revision ${jobId} (${(blob.size/1048576).toFixed(1)} MiB).`);
  } catch(error) { studioStatus("fullSongStatus",error.message,true); }
  finally { button.disabled=false; }
});

studio$("cancelFullSongTraining")?.addEventListener("click", async () => {
  try {
    const jobId=studio$("fullSongJobId").value.trim() || activeFullSongJob;
    if(!jobId) throw new Error("No active job ID.");
    await studioRequest(`/models/full-song/training-jobs/${encodeURIComponent(jobId)}`,{method:"POST"});
    studioStatus("fullSongStatus",`Cancellation requested for ${jobId}.`);
    await refreshFullSongJob();
  } catch(error) { studioStatus("fullSongStatus",error.message,true); }
});
async function loadArchitectureSummary() {
  try {
    const report=await studioRequest("/models/full-song/architecture");
    const config=report.config || report;
    const stats=studio$("architectureSummary");
    const items=[
      ["LAYERS",config.layers],
      ["HIDDEN SIZE",config.hidden_size],
      ["PARAMETERS",report.parameter_count ? Number(report.parameter_count).toLocaleString() : "See manifest"]
    ];
    if(stats && items.every(x=>x[1]!==undefined)) stats.replaceChildren(...items.map(([a,b])=>{const d=document.createElement("div"),s=document.createElement("small"),v=document.createElement("strong");s.textContent=a;v.textContent=String(b);d.append(s,v);return d;}));
  } catch(error) { studioStatus("fullSongStatus",`Architecture unavailable: ${error.message}`); }
}
loadArchitectureSummary();
const settings = (()=>{try{return JSON.parse(sessionStorage.getItem("appSettings")||"{}")}catch{return {}}})();
if(studio$("durationSummary")) studio$("durationSummary").textContent=`${settings.generationSeconds || 12} sec`;
if(studio$("temperatureSummary")) studio$("temperatureSummary").textContent=String(settings.temperature || 0.8);

const trainerSelector = studio$("trainerSelector");
if (trainerSelector) {
  const trainerPanels = {
    "full-song": studio$("fullSongTrainerPanel"),
    "spectral": studio$("spectralTrainerPanel")
  };
  const showTrainer = () => {
    for (const [key, panel] of Object.entries(trainerPanels)) {
      if (panel) panel.hidden = key !== trainerSelector.value;
    }
  };
  trainerSelector.addEventListener("change", showTrainer);
  showTrainer();
}
