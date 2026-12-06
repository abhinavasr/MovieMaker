/* 💬 Feedback: text + pictures from any page (2026-12-05). Posts to /api/feedback; admins read it
   at /admin/feedback. Pictures: paste (Ctrl/⌘+V), drop, pick files, or capture the screen. */
(function () {
  "use strict";
  var MAX = 5, MAX_BYTES = 12 * 1024 * 1024;
  var btn = document.getElementById("fb-open");
  if (!btn) return;
  var files = [], dlg = null;

  function el(tag, attrs, html) {
    var e = document.createElement(tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (html != null) e.innerHTML = html;
    return e;
  }

  function build() {
    dlg = el("dialog", {"class": "fb-dlg", "aria-labelledby": "fb-title"});
    dlg.innerHTML =
      '<form method="dialog" class="fb-form">' +
      '<h2 id="fb-title">Tell us what to improve</h2>' +
      '<p class="muted fb-sub">What were you trying to do, and what got in the way? Screenshots help a lot.</p>' +
      '<textarea id="fb-text" rows="5" maxlength="8000" placeholder="e.g. I couldn\'t find where my podcast went after it finished…"></textarea>' +
      '<div class="fb-drop" id="fb-drop" tabindex="0">' +
      '  <span>📎 Paste a screenshot (Ctrl/⌘+V), drop pictures here, or</span>' +
      '  <label class="btn tiny">choose files<input id="fb-file" type="file" accept="image/png,image/jpeg,image/webp,image/gif" multiple hidden></label>' +
      '  <button type="button" class="btn tiny" id="fb-shot" hidden>📸 Capture screen</button>' +
      '</div>' +
      '<div class="fb-thumbs" id="fb-thumbs"></div>' +
      '<p class="fb-msg" id="fb-msg" role="status" aria-live="polite"></p>' +
      '<div class="fb-btns"><button type="button" class="btn" id="fb-cancel">Cancel</button>' +
      '<button type="button" class="btn primary" id="fb-send">Send feedback</button></div>' +
      '</form>';
    document.body.appendChild(dlg);
    var drop = dlg.querySelector("#fb-drop");
    dlg.querySelector("#fb-file").addEventListener("change", function (e) { add(e.target.files); e.target.value = ""; });
    dlg.querySelector("#fb-cancel").addEventListener("click", function () { dlg.close(); });
    dlg.querySelector("#fb-send").addEventListener("click", send);
    dlg.addEventListener("paste", function (e) {
      var items = (e.clipboardData && e.clipboardData.files) || [];
      if (items.length) { e.preventDefault(); add(items); }
    });
    ["dragenter", "dragover"].forEach(function (t) {
      drop.addEventListener(t, function (e) { e.preventDefault(); drop.classList.add("on"); });
    });
    ["dragleave", "drop"].forEach(function (t) {
      drop.addEventListener(t, function (e) { e.preventDefault(); drop.classList.remove("on"); });
    });
    drop.addEventListener("drop", function (e) { add(e.dataTransfer.files); });
    var shot = dlg.querySelector("#fb-shot");
    if (navigator.mediaDevices && navigator.mediaDevices.getDisplayMedia && !/Mobi|Android/i.test(navigator.userAgent)) {
      shot.hidden = false;
      shot.addEventListener("click", capture);
    }
  }

  function msg(t, bad) {
    var m = dlg.querySelector("#fb-msg");
    m.textContent = t || "";
    m.classList.toggle("bad", !!bad);
  }

  function add(list) {
    Array.prototype.forEach.call(list || [], function (f) {
      if (!/^image\//.test(f.type)) { msg("Only pictures can be attached.", true); return; }
      if (f.size > MAX_BYTES) { msg("Each picture must be under 12 MB.", true); return; }
      if (files.length >= MAX) { msg("At most " + MAX + " pictures.", true); return; }
      files.push(f);
    });
    paint();
  }

  function paint() {
    var box = dlg.querySelector("#fb-thumbs");
    box.innerHTML = "";
    files.forEach(function (f, i) {
      var url = URL.createObjectURL(f);
      var t = el("div", {"class": "fb-thumb"});
      var img = el("img", {src: url, alt: "Attached picture " + (i + 1)});
      img.onload = function () { URL.revokeObjectURL(url); };
      var x = el("button", {type: "button", "aria-label": "Remove picture " + (i + 1), title: "Remove"}, "✕");
      x.addEventListener("click", function () { files.splice(i, 1); paint(); });
      t.appendChild(img); t.appendChild(x); box.appendChild(t);
    });
  }

  // One frame of a screen/window/tab the person picks; the dialog hides while they choose.
  function capture() {
    dlg.close();
    navigator.mediaDevices.getDisplayMedia({video: true, audio: false}).then(function (stream) {
      var v = document.createElement("video");
      v.srcObject = stream; v.muted = true;
      return v.play().then(function () {
        return new Promise(function (r) { setTimeout(r, 350); });
      }).then(function () {
        var c = document.createElement("canvas");
        c.width = v.videoWidth; c.height = v.videoHeight;
        c.getContext("2d").drawImage(v, 0, 0);
        stream.getTracks().forEach(function (t) { t.stop(); });
        return new Promise(function (r) { c.toBlob(r, "image/png"); });
      });
    }).then(function (blob) {
      open();
      if (blob) add([new File([blob], "screenshot.png", {type: "image/png"})]);
    }).catch(function () { open(); msg("Screen capture was cancelled.", false); });
  }

  function send() {
    var text = dlg.querySelector("#fb-text").value.trim();
    if (!text && !files.length) { msg("Write something or add a picture.", true); return; }
    var b = dlg.querySelector("#fb-send");
    b.disabled = true; msg("Sending…");
    var fd = new FormData();
    fd.append("text", text);
    fd.append("page", location.pathname + location.search);
    fd.append("context", JSON.stringify({
      viewport: innerWidth + "x" + innerHeight, theme: document.documentElement.dataset.theme || "",
      title: document.title, view: (new URLSearchParams(location.search)).get("view") || ""
    }));
    files.forEach(function (f, i) { fd.append("images", f, f.name || ("picture-" + (i + 1) + ".png")); });
    fetch("/api/feedback", {method: "POST", body: fd, credentials: "same-origin"})
      .then(function (r) {
        return r.json().catch(function () { return {}; }).then(function (j) {
          if (!r.ok) throw new Error(j.error || j.detail || ("HTTP " + r.status));
          return j;
        });
      })
      .then(function () {
        files = []; paint(); dlg.querySelector("#fb-text").value = "";
        msg("Thank you — we read every one of these.");
        setTimeout(function () { if (dlg.open) dlg.close(); msg(""); }, 1600);
      })
      .catch(function (e) { msg("Couldn't send: " + e.message, true); })
      .then(function () { b.disabled = false; });
  }

  function open() {
    if (!dlg) build();
    if (!dlg.open) dlg.showModal();
    dlg.querySelector("#fb-text").focus();
  }

  btn.addEventListener("click", function (e) {
    e.preventDefault();
    var top = document.getElementById("sitetop");
    if (top) top.classList.remove("open");
    open();
  });
})();
