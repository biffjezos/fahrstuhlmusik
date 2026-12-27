// Sends recordings to the server, run by the service worker so that it goes on
// when the page is left, or by the page where there is none.
//
// `job` holds the server's address and token, the recordings ({ id, name, format,
// blob, sha256; `format` names the audio that is sent, `position` which of how many it is) and, to go on with one that was broken off, its digest and upload
// ID. `halt.stopped()` ends the run, `halt.dropped(id)` leaves one recording out;
// `tell` hears what happens: each recording ends with what the server read
// from it (`facts`) or with why it did not take it (`failed`).
self.uploadRecordings = async (job, tell, halt) => {
  const send = (path, options) => self.serverRequest(job.backend, job.token, path, options);
  const megabytes = (bytes) => (bytes / 1048576).toFixed(1);
  const checkStop = () => { if (halt.stopped()) throw new Error("Stopped."); };
  // What is wrong with one file does not stop the others.
  const ofTheFile = new Set([400, 413, 422]);
  for (const { id, name, position, format, blob, sha256 } of job.recordings) {
    checkStop();
    if (halt.dropped(id)) continue;
    const audio = `/audio/${sha256}/uploads`;
    const sendFile = async () => {
      // A session the server no longer knows is replaced by a new one.
      let session = job.resume?.sha256 === sha256
        ? await send(`${audio}/${encodeURIComponent(job.resume.upload_id)}`).catch(() => null)
        : null;
      session ||= await send(audio, { method: "POST" });
      if (session.stored) {
        tell({ id, facts: session.stored, message: `Already on the server · ${position}` });
        return;
      }
      const upload = `${audio}/${encodeURIComponent(session.upload_id)}`;
      job.resume = { sha256, upload_id: session.upload_id };
      tell({ id, resume: job.resume });
      let offset = Number(session.offset || 0);
      let conflicts = 0;
      while (offset < blob.size && !halt.dropped(id)) {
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
        if (!(offset >= 0 && offset <= blob.size)) throw new Error(`The server returned an invalid upload offset for ${name}.`);
        const speed = Math.max(0, offset - before) / Math.max(1, performance.now() - began) / 1000; // MB/s
        tell({ progress: { id, done: offset, total: blob.size }, message: `Uploading ${format} · ${position} · ${megabytes(offset)} / ${megabytes(blob.size)} MB · ${speed.toFixed(2)} MB/s` });
      }
      // Removed while it was sent: the server drops what it got.
      if (halt.dropped(id)) {
        await send(`/audio/${sha256}`, { method: "DELETE" });
        return;
      }
      tell({ message: `The server is reading ${position}…` });
      const facts = await send(`${upload}/complete`, { method: "POST" });
      if (halt.dropped(id)) await send(`/audio/${sha256}`, { method: "DELETE" });
      else tell({ id, facts });
    };
    try {
      // Tried again, it goes on where the server says the upload stands.
      await self.untilReached(sendFile, { stopped: () => halt.stopped(), tell: (message) => tell({ message }) });
    } catch (error) {
      if (!ofTheFile.has(error.status)) throw error;
      tell({ id, failed: error.message });
    }
  }
};
