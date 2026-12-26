// The one upload of a dataset's recordings, run by the service worker so that
// it goes on when the page is left, or by the page where there is none.
//
// `job` holds the server's address and token, the dataset ID, the manifest's
// items, the recordings by item ID and, to go on with a recording that was
// broken off, its item and upload IDs. `tell` hears what happens.
self.uploadDataset = async (job, tell) => {
  const send = (path, options) => self.serverRequest(job.backend, job.token, path, options);
  const megabytes = (bytes) => (bytes / 1048576).toFixed(1);
  const checkStop = () => { if (self.uploadStopped) throw new Error("Stopped."); };
  for (const [index, { item_id }] of job.items.entries()) {
    checkStop();
    const item = `/datasets/${encodeURIComponent(job.datasetId)}/items/${encodeURIComponent(item_id)}`;
    const position = `${index + 1}/${job.items.length}`;
    if ((await send(`${item}/availability`)).available) {
      tell({ item_id, state: "REUSED", message: `Already on server · reused ${position} · ${item_id}` });
      continue;
    }
    const blob = job.recordings.get(item_id);
    if (!blob) throw new Error(`Prepared PCM data is missing for ${item_id}.`);
    // A session the server no longer knows is replaced by a new one.
    let session = job.resume?.item_id === item_id
      ? await send(`${item}/uploads/${encodeURIComponent(job.resume.upload_id)}`).catch(() => null)
      : null;
    session ||= await send(`${item}/uploads`, { method: "POST" });
    if (blob.size > session.max_bytes) {
      throw new Error(`${item_id} exceeds the server's ${megabytes(session.max_bytes)} MB per-file upload limit.`);
    }
    const upload = `${item}/uploads/${encodeURIComponent(session.upload_id)}`;
    job.resume = { item_id, upload_id: session.upload_id };
    tell({ item_id, state: "UPLOADING", resume: job.resume });
    let offset = Number(session.offset || 0);
    let conflicts = 0;
    while (offset < blob.size) {
      checkStop();
      const began = performance.now();
      const before = offset;
      try {
        ({ offset } = await send(`${upload}/chunks`, {
          method: "PUT",
          headers: { "Content-Type": "application/octet-stream", "Upload-Offset": String(offset) },
          body: blob.slice(offset, offset + session.chunk_size),
        }));
        conflicts = 0;
      } catch (error) {
        // The server has another offset than we do: ask for it and go on there.
        if (error.status !== 409 || conflicts++ >= 3) throw error;
        ({ offset } = await send(upload));
      }
      if (!(offset >= 0 && offset <= blob.size)) throw new Error(`The server returned an invalid upload offset for ${item_id}.`);
      const speed = Math.max(0, offset - before) / Math.max(1, performance.now() - began) / 1000; // MB/s
      tell({ message: `Uploading ${position} · ${item_id} · ${megabytes(offset)} / ${megabytes(blob.size)} MB · ${speed.toFixed(2)} MB/s` });
    }
    await send(`${upload}/complete`, { method: "POST" });
    tell({ item_id, state: "UPLOADED" });
  }
};
