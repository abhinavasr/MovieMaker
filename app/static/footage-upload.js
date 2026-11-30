/* Uploading the person's own footage in pieces (app/footage.py). Shared by the New production
 * form and the editor's Footage tab (2026-11-30). Each file goes up in 32 MB pieces (Cloudflare
 * refuses bodies over 100 MB); a dropped piece is retried with back-off, and picking the same
 * file again after a reload carries on from what the studio already has. */
window.FootageUpload = (() => {
  async function json(r) { return r.json().catch(() => ({})); }
  async function start(pid, file) {
    const r = await fetch(`/api/editor/${pid}/media`, {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({name: file.name, size: file.size, mime: file.type || ""})});
    if (r.status === 401) { location.href = "/login"; throw new Error("signed out"); }
    const j = await json(r);
    if (!r.ok) throw new Error(j.detail || j.error || r.statusText);
    return j;
  }
  /* upload(pid, file, {onStart(id), onProgress(sent, size), cancelled()}) -> media id */
  async function upload(pid, file, opts = {}) {
    const st = await start(pid, file);
    if (opts.onStart) opts.onStart(st.id);
    let off = st.received || 0, tries = 0;
    if (opts.onProgress) opts.onProgress(off, file.size);
    while (off < file.size) {
      if (opts.cancelled && opts.cancelled()) return st.id;
      try {
        const r = await fetch(`/api/editor/${pid}/media/${st.id}/chunk?offset=${off}`, {method: "PUT", body: file.slice(off, off + st.chunk)});
        if (r.status === 409) {
          const j = await json(r);
          try { off = JSON.parse(j.detail).received; } catch (_) { throw new Error("the upload got out of step"); }
          continue;
        }
        if (r.status === 401) { location.href = "/login"; throw new Error("signed out"); }
        if (!r.ok) { const j = await json(r); const e = new Error(j.detail || r.statusText); e.fatal = r.status === 413 || r.status === 404; throw e; }
        off = (await r.json()).received; tries = 0;
        if (opts.onProgress) opts.onProgress(off, file.size);
      } catch (e) {
        if (e.fatal || ++tries > 8) throw e;
        await new Promise((res) => setTimeout(res, Math.min(20000, 1000 * 2 ** tries)));
      }
    }
    const r = await fetch(`/api/editor/${pid}/media/${st.id}/done`, {method: "POST"});
    if (!r.ok) throw new Error((await json(r)).detail || r.statusText);
    return st.id;
  }
  /* Several files, two at a time. onEach(index, state) with state {sent, size, done, error}. */
  async function uploadAll(pid, files, onEach, cancelled) {
    let next = 0;
    const one = async () => {
      while (next < files.length) {
        const i = next++, f = files[i];
        try {
          await upload(pid, f, {onProgress: (sent, size) => onEach(i, {sent, size}), cancelled});
          onEach(i, {sent: f.size, size: f.size, done: true});
        } catch (e) { onEach(i, {sent: 0, size: f.size, error: e.message}); }
      }
    };
    await Promise.all([one(), one()]);
  }
  /* Files on the clipboard (Ctrl+V / ⌘V): copied files, or a screenshot. A pasted picture is
   * always called "image.png", so each gets its own name. Text pastes return []. */
  function pasted(e) {
    const files = [...(e.clipboardData?.files || [])];
    return files.map((f, i) => /^image\.(png|jpe?g|gif|webp)$/i.test(f.name) || !f.name
      ? new File([f], `pasted-${new Date().toISOString().replace(/[-:T]/g, "").slice(0, 14)}-${i + 1}.${(f.type.split("/")[1] || "png").replace("jpeg", "jpg")}`, {type: f.type})
      : f);
  }
  const ACCEPT = "video/*,image/*,audio/*,.mov,.mp4,.m4v,.heic,.heif,.mp3,.m4a,.wav";
  return {upload, uploadAll, pasted, ACCEPT, MAX: 2 * 1024 ** 3};
})();
