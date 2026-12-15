const studio$ = (id) => document.getElementById(id);
let studioManifest = null;
let tokenizationReport = null;
let activeFullSongJob = null;

function studioConnection() {
  const base = (sessionStorage.getItem("backendUrl") || "").replace(/\/+$/, "");
  const token = sessionStorage.getItem("backendToken") || "";
  if (!base) throw new Error("Save a backend URL in the connection panel first.");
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
  if (!value) throw new Error("Load a dataset manifest or enter a dataset ID.");
  return value;
}
function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return "—";
  const units = ["B","KB","MB","GB"]; let value = bytes, index = 0;
  while (value >= 1024 && index < units.length - 1) { value /= 1024; index++; }
  return `${value.toFixed(index ? 1 : 0)} ${units[index]}`;
}

studio$("datasetManifestFile")?.addEventListener("change", async (event) => {
  const file = event.target.files?.[0]; if (!file) return;
  try {
    studioManifest = JSON.parse(await file.text());
    studio$("fullSongDatasetId").value = studioManifest.dataset_id || "";
    studioStatus("datasetStatus", `Loaded manifest ${studioManifest.dataset_id || "(missing ID)"} · ${studioManifest.items?.length || 0} items. Validate before uploading audio.`);
    studioStatus("pipelineStatus", "Manifest loaded. Validate it, then upload the matching audio files.");
  } catch (error) {
    studioManifest = null;
    studioStatus("datasetStatus", `Invalid JSON: ${error.message}`, true);
  }
});

studio$("validateDataset")?.addEventListener("click", async () => {
  try {
    if (!studioManifest) {
      const file = studio$("datasetManifestFile").files?.[0];
      if (!file) throw new Error("Choose a dataset manifest JSON file first.");
      studioManifest = JSON.parse(await file.text());
    }
    const result = await studioRequest("/datasets/validate", { method:"POST", json:studioManifest });
    studio$("fullSongDatasetId").value = result.dataset_id;
    studioStatus("datasetStatus", `✓ Valid manifest · ${result.item_count} items · ${Math.round(result.total_duration_ms/60000)} minutes · train ${result.splits.train} / validation ${result.splits.validation} / test ${result.splits.test}. Rights declarations still require your review.`);
    studioStatus("pipelineStatus", "Manifest validated and stored. Next upload the source audio files.");
  } catch (error) { studioStatus("datasetStatus", error.message, true); }
});

studio$("uploadDatasetAudio")?.addEventListener("click", async () => {
  try {
    if (!studioManifest) throw new Error("Load and validate a dataset manifest first.");
    const files = [...(studio$("datasetAudioFiles").files || [])];
    if (!files.length) throw new Error("Choose the audio files to upload.");
    const byName = new Map(files.map(file => [file.name.toLowerCase(), file]));
    const missing = [];
    let uploaded = 0;
    for (const item of studioManifest.items) {
      const file = byName.get(item.item_id.toLowerCase()) ||
        files.find(candidate => candidate.name.toLowerCase().startsWith(item.item_id.toLowerCase() + "."));
      if (!file) { missing.push(item.item_id); continue; }
      studioStatus("datasetUploadStatus", `Uploading ${item.item_id} · ${uploaded+1}/${studioManifest.items.length} · ${formatBytes(file.size)}…`);
      const digest = [...new Uint8Array(await crypto.subtle.digest("SHA-256", await file.arrayBuffer()))].map(x => x.toString(16).padStart(2,"0")).join("");
      if (digest.toLowerCase() !== item.audio_sha256.toLowerCase()) throw new Error(`SHA-256 mismatch for ${file.name}; no upload was sent for this file.`);
      const { base, token } = studioConnection();
      const headers = new Headers({"Content-Type": file.type || "application/octet-stream", "X-Content-SHA256": digest});
      if (token) headers.set("Authorization", `Bearer ${token}`);
      const response = await fetch(`${base}/datasets/${encodeURIComponent(studioManifest.dataset_id)}/items/${encodeURIComponent(item.item_id)}/audio`, {method:"POST",headers,body:file});
      if (!response.ok) { const message=await response.text(); throw new Error(`Upload ${item.item_id} failed: ${response.status} ${message}`); }
      uploaded++;
    }
    studioStatus("datasetUploadStatus", `Uploaded ${uploaded} item(s).${missing.length ? ` Missing manifest items: ${missing.join(", ")}.` : " All manifest audio items are present."}`, missing.length>0);
    studioStatus("pipelineStatus", "Audio ingestion finished. EnCodec tokenization can now run.");
  } catch (error) { studioStatus("datasetUploadStatus", error.message, true); }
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

studio$("initializeFullSong")?.addEventListener("click", async () => {
  const button = studio$("initializeFullSong"); button.disabled = true;
  try {
    const modelId = studio$("fullSongModelId").value.trim();
    const seed = Number(studio$("fullSongSeed").value);
    if (!modelId || !/^[a-zA-Z0-9_-]{1,96}$/.test(modelId)) throw new Error("Model ID must use 1–96 letters, digits, hyphens, or underscores.");
    if (!Number.isSafeInteger(seed) || seed < 0) throw new Error("Seed must be a non-negative integer.");
    const result = await studioRequest("/models/full-song/initialize", {method:"POST",json:{model_id:modelId,seed}});
    studioStatus("fullSongStatus", `Initialized ${modelId}. Artifact manifest: ${JSON.stringify(result)}`);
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
    studioStatus("fullSongStatus",`Imported and validated artifact for ${modelId}. ${JSON.stringify(result.manifest || {})}`);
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
