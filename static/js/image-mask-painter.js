/* Mask painter for the chat image lightbox: the user paints over the part of
 * an image they want changed, and the painted area is uploaded as a mask the
 * assistant edits with (chat_generate_image mask=...).
 *
 * The painting is kept as a list of strokes and redrawn on a canvas that has
 * the image's natural pixel size (CSS-scaled onto the displayed image), so the
 * exported mask always matches the image exactly and undo costs no memory.
 * Export: painted pixels white, everything else black, PNG.
 *
 * Usage (chat.html):
 *   WilfredMaskPainter.init({ lightbox, img, enabled, getThreadId, getCsrfToken,
 *                             onDone({image, mask}), onError(message),
 *                             onPaintChange(painting) [optional] });
 *   WilfredMaskPainter.refresh();   // after the lightbox opens on an image
 *   WilfredMaskPainter.reset();     // when the lightbox closes
 */
(function () {
  "use strict";

  var ASSET_RE = /\/chat\/asset\/([0-9a-fA-F-]{36})\/?(?:[?#].*)?$/;
  var STROKE = "rgb(196, 120, 52)"; // copper: reads on light and dark pictures
  var cfg = null;
  var ui = null; // built on first use
  var state = { painting: false, tool: "brush", strokes: [], current: null, brush: 40, busy: false };

  function assetIdOf(src) {
    var m = ASSET_RE.exec(src || "");
    return m ? m[1] : "";
  }

  function el(tag, styles, text) {
    var node = document.createElement(tag);
    if (styles) node.style.cssText = styles;
    if (text) node.textContent = text;
    return node;
  }

  var BTN =
    "display:inline-flex;align-items:center;gap:6px;height:36px;padding:0 12px;border:0;" +
    "border-radius:8px;font-size:13px;font-weight:500;cursor:pointer;color:#fff;" +
    "background:rgba(255,255,255,0.14);";

  function button(label, extra) {
    var b = el("button", BTN + (extra || ""), label);
    b.type = "button";
    return b;
  }

  function build() {
    var lb = cfg.lightbox;
    var start = button("Edit area", "position:absolute;top:16px;left:16px;background:rgba(0,0,0,0.45);display:none;");
    start.title = "Paint over the part of the image you want changed";

    var canvas = el(
      "canvas",
      "position:absolute;display:none;opacity:0.6;cursor:crosshair;touch-action:none;border-radius:8px;"
    );

    var bar = el(
      "div",
      "position:absolute;left:50%;bottom:16px;transform:translateX(-50%);display:none;align-items:center;" +
        "gap:8px;flex-wrap:wrap;justify-content:center;max-width:95vw;padding:8px 10px;border-radius:12px;" +
        "background:rgba(6,21,14,0.92);box-shadow:0 8px 24px rgba(0,0,0,0.4);color:#fff;font-size:13px;"
    );
    var brush = button("Brush");
    var rect = button("Rectangle");
    var sizeLabel = el("label", "display:inline-flex;align-items:center;gap:6px;color:#fff;", "Size");
    var size = el("input", "width:96px;");
    size.type = "range";
    size.min = "1";
    size.max = "20";
    size.value = "5";
    size.setAttribute("aria-label", "Brush size");
    sizeLabel.appendChild(size);
    var undo = button("Undo");
    var clear = button("Clear");
    var cancel = button("Cancel");
    var done = button("Use this area", "background:var(--color-brand,#1f5c3d);");
    var hint = el("span", "flex-basis:100%;text-align:center;opacity:0.8;font-size:12px;",
      "Paint over what should change. The rest of the image is kept.");
    [brush, rect, sizeLabel, undo, clear, cancel, done, hint].forEach(function (n) { bar.appendChild(n); });

    lb.appendChild(canvas);
    lb.appendChild(start);
    lb.appendChild(bar);

    ui = { start: start, canvas: canvas, bar: bar, brush: brush, rect: rect, size: size, undo: undo, clear: clear, cancel: cancel, done: done };

    start.addEventListener("click", enterPaintMode);
    cancel.addEventListener("click", exitPaintMode);
    brush.addEventListener("click", function () { setTool("brush"); });
    rect.addEventListener("click", function () { setTool("rect"); });
    undo.addEventListener("click", function () { state.strokes.pop(); redraw(); syncButtons(); });
    clear.addEventListener("click", function () { state.strokes = []; redraw(); syncButtons(); });
    size.addEventListener("input", applyBrushSize);
    done.addEventListener("click", submit);

    canvas.addEventListener("pointerdown", onDown);
    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerup", onUp);
    canvas.addEventListener("pointercancel", onUp);
    window.addEventListener("resize", function () { if (state.painting) placeCanvas(); });
  }

  function setTool(tool) {
    state.tool = tool;
    ui.brush.style.outline = tool === "brush" ? "2px solid #fff" : "none";
    ui.rect.style.outline = tool === "rect" ? "2px solid #fff" : "none";
  }

  function applyBrushSize() {
    // The slider is a percentage of the image's longer side, so a stroke looks
    // the same on screen whatever the image's resolution.
    var longer = Math.max(ui.canvas.width, ui.canvas.height) || 1024;
    state.brush = Math.max(4, Math.round((longer * Number(ui.size.value)) / 100));
  }

  function syncButtons() {
    var empty = state.strokes.length === 0;
    ui.undo.disabled = ui.clear.disabled = empty || state.busy;
    ui.done.disabled = empty || state.busy;
    [ui.undo, ui.clear, ui.done].forEach(function (b) { b.style.opacity = b.disabled ? "0.45" : "1"; });
    ui.done.textContent = state.busy ? "Saving…" : "Use this area";
  }

  function placeCanvas() {
    var img = cfg.img.getBoundingClientRect();
    var box = cfg.lightbox.getBoundingClientRect();
    ui.canvas.style.left = img.left - box.left + "px";
    ui.canvas.style.top = img.top - box.top + "px";
    ui.canvas.style.width = img.width + "px";
    ui.canvas.style.height = img.height + "px";
  }

  function enterPaintMode() {
    var img = cfg.img;
    if (!img.naturalWidth || !img.naturalHeight) return;
    state.painting = true;
    state.strokes = [];
    state.current = null;
    state.busy = false;
    ui.canvas.width = img.naturalWidth;
    ui.canvas.height = img.naturalHeight;
    // Leave room for the toolbar under the picture.
    img.dataset.wfMaxHeight = img.style.maxHeight;
    img.style.maxHeight = "76vh";
    img.style.marginBottom = "84px";
    ui.start.style.display = "none";
    ui.canvas.style.display = "block";
    ui.bar.style.display = "flex";
    setTool("brush");
    applyBrushSize();
    redraw();
    syncButtons();
    // The image's box changes with the max-height above: place after layout.
    requestAnimationFrame(placeCanvas);
    if (cfg.onPaintChange) cfg.onPaintChange(true);
  }

  function exitPaintMode() {
    if (!ui) return;
    if (state.painting) {
      cfg.img.style.maxHeight = cfg.img.dataset.wfMaxHeight || "";
      cfg.img.style.marginBottom = "";
    }
    state.painting = false;
    state.strokes = [];
    state.current = null;
    ui.canvas.style.display = "none";
    ui.bar.style.display = "none";
    if (cfg.onPaintChange) cfg.onPaintChange(false);
    refresh();
  }

  function point(e) {
    var r = ui.canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - r.left) * ui.canvas.width) / (r.width || 1),
      y: ((e.clientY - r.top) * ui.canvas.height) / (r.height || 1),
    };
  }

  function onDown(e) {
    if (state.busy || (e.button !== undefined && e.button !== 0)) return;
    e.preventDefault();
    try { ui.canvas.setPointerCapture(e.pointerId); } catch (err) { /* older browsers */ }
    var p = point(e);
    state.current = state.tool === "rect"
      ? { type: "rect", from: p, to: p }
      : { type: "brush", size: state.brush, points: [p] };
    redraw();
  }

  function onMove(e) {
    if (!state.current) return;
    var p = point(e);
    if (state.current.type === "rect") state.current.to = p;
    else state.current.points.push(p);
    redraw();
  }

  function onUp() {
    if (!state.current) return;
    var s = state.current;
    state.current = null;
    // A rectangle with no area is a stray click, not a mark.
    var empty = s.type === "rect" && (Math.abs(s.to.x - s.from.x) < 2 || Math.abs(s.to.y - s.from.y) < 2);
    if (!empty) state.strokes.push(s);
    redraw();
    syncButtons();
  }

  function drawStroke(ctx, s) {
    if (s.type === "rect") {
      ctx.fillRect(
        Math.min(s.from.x, s.to.x), Math.min(s.from.y, s.to.y),
        Math.abs(s.to.x - s.from.x), Math.abs(s.to.y - s.from.y)
      );
      return;
    }
    ctx.lineWidth = s.size;
    ctx.beginPath();
    ctx.moveTo(s.points[0].x, s.points[0].y);
    // A single tap still leaves a dot.
    if (s.points.length === 1) ctx.lineTo(s.points[0].x + 0.01, s.points[0].y);
    for (var i = 1; i < s.points.length; i++) ctx.lineTo(s.points[i].x, s.points[i].y);
    ctx.stroke();
  }

  function paint(ctx, color) {
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    state.strokes.forEach(function (s) { drawStroke(ctx, s); });
    if (state.current) drawStroke(ctx, state.current);
  }

  function redraw() {
    var ctx = ui.canvas.getContext("2d");
    ctx.clearRect(0, 0, ui.canvas.width, ui.canvas.height);
    paint(ctx, STROKE);
  }

  function exportMask() {
    var out = document.createElement("canvas");
    out.width = ui.canvas.width;
    out.height = ui.canvas.height;
    var ctx = out.getContext("2d");
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, out.width, out.height);
    paint(ctx, "#fff");
    return new Promise(function (resolve) { out.toBlob(resolve, "image/png"); });
  }

  function submit() {
    if (state.busy || !state.strokes.length) return;
    var assetId = assetIdOf(cfg.img.currentSrc || cfg.img.src);
    var threadId = cfg.getThreadId();
    if (!assetId || !threadId) return;
    state.busy = true;
    syncButtons();
    exportMask()
      .then(function (blob) {
        if (!blob) throw new Error("Could not read the marked area.");
        var form = new FormData();
        form.append("asset_id", assetId);
        form.append("mask", blob, "mask.png");
        return fetch("/chat/api/threads/" + encodeURIComponent(threadId) + "/image-mask/", {
          method: "POST",
          credentials: "same-origin",
          headers: { "X-CSRFToken": cfg.getCsrfToken() },
          body: form,
        });
      })
      .then(function (resp) {
        return resp.json().catch(function () { return {}; }).then(function (data) {
          if (!resp.ok || !data.mask_id) throw new Error(data.error || "Could not save the marked area.");
          return data;
        });
      })
      .then(function (data) {
        state.busy = false;
        cfg.onDone({ image: data.asset_id, mask: data.mask_id });
      })
      .catch(function (err) {
        state.busy = false;
        syncButtons();
        cfg.onError((err && err.message) || "Could not save the marked area.");
      });
  }

  // Show "Edit area" when the lightbox holds one of our stored images.
  function refresh() {
    if (!cfg || !cfg.enabled) return;
    if (!ui) build();
    var ok = !state.painting && !!assetIdOf(cfg.img.currentSrc || cfg.img.src) && !!cfg.getThreadId();
    ui.start.style.display = ok ? "inline-flex" : "none";
  }

  function reset() {
    if (!cfg || !ui) return;
    exitPaintMode();
    ui.start.style.display = "none";
  }

  window.WilfredMaskPainter = {
    init: function (options) { cfg = options; },
    refresh: refresh,
    reset: reset,
    isPainting: function () { return state.painting; },
  };
})();
