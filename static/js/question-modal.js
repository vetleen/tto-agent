/*
 * The question pop-up for chat_ask_user_question.
 *
 * The agent asks 1-4 multiple-choice questions (options may carry an image from
 * the thread); its turn ends there. The user picks, and the answer goes out as an
 * ordinary user message (opts.onSubmit(text) → chat.html's sendMessage). "Not now"
 * closes the pop-up; the bar above the composer reopens it while the question is
 * pending. Any message the user sends clears it (WilfredQuestion.clear()).
 *
 * API: WilfredQuestion.init({onSubmit, onLightbox(src, alt, gallery)}), .show(payload, {open}),
 * .open(), .close(), .clear(), .pending().
 */
(function () {
  "use strict";

  var state = { payload: null, step: 0, answers: [] };
  var opts = { onSubmit: null, onLightbox: null };
  var modal, titleEl, tabsEl, bodyEl, backBtn, nextBtn, laterBtn, closeBtn, bar, barOpen;

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function assetSrc(id) { return "/chat/asset/" + encodeURIComponent(id) + "/"; }

  function questions() { return (state.payload && state.payload.questions) || []; }

  function isAnswered(i) {
    var a = state.answers[i];
    if (!a) return false;
    return a.picked.length > 0 || (a.otherOn && a.other.trim().length > 0);
  }
  function allAnswered() {
    for (var i = 0; i < questions().length; i++) if (!isAnswered(i)) return false;
    return questions().length > 0;
  }

  // One plain-text answer: each question, then "→ " and what was chosen.
  function composeAnswer() {
    return questions().map(function (q, i) {
      var a = state.answers[i];
      var parts = [];
      if (a.picked.length) parts.push(a.picked.join(", "));
      if (a.otherOn && a.other.trim()) parts.push("Other: " + a.other.trim());
      return q.question + "\n→ " + parts.join("; ");
    }).join("\n\n");
  }

  // The current question's pictures in on-screen order (question images, then
  // option images): the lightbox steps through them with ←/→.
  function currentGallery() {
    var q = questions()[state.step];
    if (!q) return [];
    var items = (q.images || []).map(function (img) {
      return { src: assetSrc(img.asset_id), alt: img.description || "", caption: img.description || "Image" };
    });
    q.options.forEach(function (o) {
      if (o.image) items.push({ src: assetSrc(o.image.asset_id), alt: o.image.description || "", caption: o.label });
    });
    return items;
  }

  function imageThumb(img, size, idx) {
    return '<button type="button" class="wfq-img" data-idx="' + idx + '" data-src="' + esc(assetSrc(img.asset_id)) + '" data-alt="' + esc(img.description || "") + '"'
      + ' title="Enlarge" style="display:block;padding:0;border:1px solid var(--color-default-subtle);border-radius:8px;overflow:hidden;background:var(--color-neutral-secondary-soft);cursor:zoom-in;width:' + size + ';">'
      + '<img src="' + esc(assetSrc(img.asset_id)) + '" alt="' + esc(img.description || "") + '" loading="lazy" style="display:block;width:100%;height:auto;max-height:260px;object-fit:contain;"></button>';
  }

  // An option's picture: clicking it selects the option (it is most of the
  // card); the corner button enlarges it.
  function optionImage(img, idx) {
    return '<div style="position:relative;border:1px solid var(--color-default-subtle);border-radius:8px;overflow:hidden;background:var(--color-neutral-secondary-soft);">'
      + '<img src="' + esc(assetSrc(img.asset_id)) + '" alt="' + esc(img.description || "") + '" loading="lazy" style="display:block;width:100%;height:auto;max-height:260px;object-fit:contain;">'
      + '<button type="button" class="wfq-img" data-idx="' + idx + '" data-src="' + esc(assetSrc(img.asset_id)) + '" data-alt="' + esc(img.description || "") + '" aria-label="Enlarge image" title="Enlarge"'
      + ' style="position:absolute;top:6px;right:6px;width:28px;height:28px;display:inline-flex;align-items:center;justify-content:center;border:0;border-radius:6px;background:rgba(0,0,0,.55);color:#fff;cursor:zoom-in;">'
      + '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 3h6v6"/><path d="M9 21H3v-6"/><path d="M21 3l-7 7"/><path d="M3 21l7-7"/></svg>'
      + "</button></div>";
  }

  function renderTabs() {
    var qs = questions();
    if (qs.length < 2) { tabsEl.innerHTML = ""; tabsEl.style.display = "none"; return; }
    tabsEl.style.display = "flex";
    tabsEl.innerHTML = qs.map(function (q, i) {
      var on = i === state.step;
      var done = isAnswered(i);
      return '<button type="button" class="wfq-tab" data-step="' + i + '" aria-current="' + (on ? "step" : "false") + '"'
        + ' style="display:inline-flex;align-items:center;gap:6px;height:28px;padding:0 10px;border-radius:999px;font-size:12px;font-weight:600;cursor:pointer;'
        + 'border:1px solid ' + (on ? "var(--color-brand)" : "var(--color-default-subtle)") + ';'
        + 'background:' + (on ? "var(--color-brand-softer)" : "transparent") + ';color:' + (on ? "var(--color-fg-brand)" : "var(--color-body)") + ';">'
        + (done ? '<svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>' : "")
        + esc(q.header || ("Question " + (i + 1))) + "</button>";
    }).join("");
  }

  function optionCard(o, j, multi, checked, withImages, imgIdx) {
    var role = multi ? "checkbox" : "radio";
    var mark = multi
      ? '<span style="flex:none;width:16px;height:16px;border-radius:4px;border:1.5px solid ' + (checked ? "var(--color-brand)" : "var(--color-default-medium)") + ';background:' + (checked ? "var(--color-brand)" : "transparent") + ';display:inline-flex;align-items:center;justify-content:center;color:var(--color-on-brand);">' + (checked ? '<svg viewBox="0 0 24 24" width="11" height="11" fill="none" stroke="currentColor" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>' : "") + "</span>"
      : '<span style="flex:none;width:16px;height:16px;border-radius:999px;border:1.5px solid ' + (checked ? "var(--color-brand)" : "var(--color-default-medium)") + ';display:inline-flex;align-items:center;justify-content:center;">' + (checked ? '<span style="width:8px;height:8px;border-radius:999px;background:var(--color-brand);"></span>' : "") + "</span>";
    var badge = o.recommended
      ? ' <span style="font-size:11px;font-weight:600;padding:1px 7px;border-radius:999px;background:var(--color-brand-softer);color:var(--color-fg-brand);white-space:nowrap;">Recommended</span>'
      : "";
    return '<div class="wfq-opt" role="' + role + '" aria-checked="' + (checked ? "true" : "false") + '" tabindex="0" data-opt="' + j + '"'
      + ' style="display:flex;flex-direction:column;gap:8px;padding:12px;border-radius:10px;cursor:pointer;'
      + 'border:1px solid ' + (checked ? "var(--color-brand)" : "var(--color-default-subtle)") + ';'
      + 'background:' + (checked ? "var(--color-brand-softer)" : "var(--color-neutral-primary-soft)") + ';">'
      + (withImages && o.image ? optionImage(o.image, imgIdx) : "")
      + '<div style="display:flex;gap:10px;align-items:flex-start;">' + mark
      + '<div style="min-width:0;"><div style="font-size:14px;font-weight:600;color:var(--color-heading);line-height:1.35;">' + esc(o.label) + badge + "</div>"
      + (o.description ? '<div style="font-size:13px;color:var(--color-body);line-height:1.45;margin-top:2px;">' + esc(o.description) + "</div>" : "")
      + "</div></div></div>";
  }

  function renderBody() {
    var q = questions()[state.step];
    var a = state.answers[state.step];
    if (!q || !a) { bodyEl.innerHTML = ""; return; }
    var withImages = q.options.some(function (o) { return !!o.image; });
    var html = '<p style="margin:0 0 12px;font-size:15px;line-height:1.5;color:var(--color-heading);white-space:pre-wrap;">' + esc(q.question) + "</p>";
    if (q.images && q.images.length) {
      html += '<div style="display:grid;grid-template-columns:repeat(' + Math.min(q.images.length, 2) + ',minmax(0,1fr));gap:8px;margin-bottom:14px;">'
        + q.images.map(function (img, k) { return imageThumb(img, "100%", k); }).join("") + "</div>";
    }
    if (q.multi_select) html += '<p style="margin:0 0 8px;font-size:12px;color:var(--color-body-subtle);">Pick one or more.</p>';
    html += '<div role="' + (q.multi_select ? "group" : "radiogroup") + '" aria-label="' + esc(q.header || q.question) + '" style="display:grid;grid-template-columns:' + (withImages ? "repeat(2,minmax(0,1fr))" : "1fr") + ';gap:8px;">';
    var imgIdx = (q.images || []).length;  // gallery index of the next option image
    q.options.forEach(function (o, j) {
      html += optionCard(o, j, q.multi_select, a.picked.indexOf(o.label) !== -1, withImages, o.image ? imgIdx++ : -1);
    });
    html += "</div>";
    // "Other": always offered, free text.
    html += '<div class="wfq-other" role="' + (q.multi_select ? "checkbox" : "radio") + '" aria-checked="' + (a.otherOn ? "true" : "false") + '" tabindex="0"'
      + ' style="margin-top:8px;padding:12px;border-radius:10px;cursor:pointer;border:1px solid ' + (a.otherOn ? "var(--color-brand)" : "var(--color-default-subtle)") + ';background:' + (a.otherOn ? "var(--color-brand-softer)" : "var(--color-neutral-primary-soft)") + ';">'
      + '<div style="font-size:14px;font-weight:600;color:var(--color-heading);">Other</div>'
      + (a.otherOn
        ? '<textarea class="wfq-other-text" rows="2" placeholder="Answer in your own words" style="margin-top:8px;width:100%;font-family:var(--font-sans);font-size:14px;color:var(--color-heading);background:var(--color-neutral-primary-medium);border:1px solid var(--color-default-subtle);border-radius:8px;padding:8px 10px;resize:vertical;">' + esc(a.other) + "</textarea>"
        : '<div style="font-size:13px;color:var(--color-body);margin-top:2px;">Answer in your own words.</div>')
      + "</div>";
    bodyEl.innerHTML = html;
    var ta = bodyEl.querySelector(".wfq-other-text");
    if (ta) {
      ta.addEventListener("click", function (e) { e.stopPropagation(); });
      ta.addEventListener("keydown", function (e) { e.stopPropagation(); });
      ta.addEventListener("input", function () { a.other = ta.value; renderTabs(); renderFooter(); });
    }
  }

  function renderFooter() {
    var qs = questions();
    var last = state.step >= qs.length - 1;
    backBtn.style.display = state.step > 0 ? "" : "none";
    nextBtn.textContent = last ? "Send answer" : "Next";
    nextBtn.disabled = last ? !allAnswered() : !isAnswered(state.step);
  }

  function render() {
    renderTabs(); renderBody(); renderFooter();
  }

  function toggleOption(j) {
    var q = questions()[state.step]; var a = state.answers[state.step];
    var label = q.options[j].label;
    var at = a.picked.indexOf(label);
    if (q.multi_select) {
      if (at === -1) a.picked.push(label); else a.picked.splice(at, 1);
    } else {
      a.picked = at === -1 ? [label] : [];
      a.otherOn = false;
    }
    render();
  }
  function toggleOther() {
    var q = questions()[state.step]; var a = state.answers[state.step];
    if (a.otherOn && !q.multi_select) return;  // a radio stays on; the text box takes clicks
    a.otherOn = !a.otherOn;
    if (a.otherOn && !q.multi_select) a.picked = [];
    render();
    if (a.otherOn) { var ta = bodyEl.querySelector(".wfq-other-text"); if (ta) ta.focus(); }
  }

  function next() {
    var qs = questions();
    if (state.step < qs.length - 1) { if (isAnswered(state.step)) { state.step++; render(); } return; }
    if (!allAnswered()) return;
    var text = composeAnswer();
    if (opts.onSubmit && opts.onSubmit(text) === false) return;
    clear();
  }

  function open() {
    if (!state.payload || !modal) return;
    modal.classList.remove("hidden");
    modal.setAttribute("aria-hidden", "false");
    setTimeout(function () {
      var first = bodyEl.querySelector('.wfq-opt[aria-checked="true"]') || bodyEl.querySelector(".wfq-opt");
      if (first) first.focus();
    }, 0);
  }
  function close() {
    if (!modal) return;
    modal.classList.add("hidden");
    modal.setAttribute("aria-hidden", "true");
  }
  function clear() {
    state.payload = null; state.answers = []; state.step = 0;
    close();
    if (bar) bar.classList.add("hidden");
  }
  function show(payload, showOpts) {
    if (!payload || !payload.questions || !payload.questions.length) return;
    if (state.payload && state.payload.tool_call_id === payload.tool_call_id) {
      if (!showOpts || showOpts.open !== false) open();
      return;
    }
    state.payload = payload; state.step = 0;
    state.answers = payload.questions.map(function () { return { picked: [], other: "", otherOn: false }; });
    render();
    if (bar) bar.classList.remove("hidden");
    if (!showOpts || showOpts.open !== false) open();
  }

  function init(o) {
    opts = Object.assign(opts, o || {});
    modal = document.getElementById("question-modal");
    if (!modal) return;
    titleEl = document.getElementById("question-modal-title");
    tabsEl = document.getElementById("question-modal-tabs");
    bodyEl = document.getElementById("question-modal-body");
    backBtn = document.getElementById("question-modal-back");
    nextBtn = document.getElementById("question-modal-next");
    laterBtn = document.getElementById("question-modal-later");
    closeBtn = document.getElementById("question-modal-close");
    bar = document.getElementById("question-bar");
    barOpen = document.getElementById("question-bar-open");

    nextBtn.addEventListener("click", next);
    backBtn.addEventListener("click", function () { if (state.step > 0) { state.step--; render(); } });
    laterBtn.addEventListener("click", close);
    closeBtn.addEventListener("click", close);
    if (barOpen) barOpen.addEventListener("click", open);
    modal.addEventListener("click", function (e) { if (e.target === modal) close(); });
    tabsEl.addEventListener("click", function (e) {
      var t = e.target.closest(".wfq-tab"); if (!t) return;
      state.step = parseInt(t.getAttribute("data-step"), 10) || 0; render();
    });
    bodyEl.addEventListener("click", function (e) {
      var img = e.target.closest(".wfq-img");
      if (img) {
        e.stopPropagation();
        if (opts.onLightbox) opts.onLightbox(img.getAttribute("data-src"), img.getAttribute("data-alt"),
          { items: currentGallery(), index: parseInt(img.getAttribute("data-idx"), 10) || 0 });
        return;
      }
      var opt = e.target.closest(".wfq-opt");
      if (opt) { toggleOption(parseInt(opt.getAttribute("data-opt"), 10)); return; }
      if (e.target.closest(".wfq-other")) toggleOther();
    });
    bodyEl.addEventListener("keydown", function (e) {
      if (e.key !== "Enter" && e.key !== " ") return;
      var opt = e.target.closest(".wfq-opt");
      if (opt) { e.preventDefault(); toggleOption(parseInt(opt.getAttribute("data-opt"), 10)); return; }
      if (e.target.classList && e.target.classList.contains("wfq-other")) { e.preventDefault(); toggleOther(); }
    });
    document.addEventListener("keydown", function (e) {
      if (e.key !== "Escape" || modal.classList.contains("hidden")) return;
      // Esc on an enlarged image closes only the image.
      var lb = document.getElementById("image-lightbox");
      if (lb && !lb.classList.contains("hidden")) return;
      close();
    });
  }

  window.WilfredQuestion = {
    init: init, show: show, open: open, close: close, clear: clear,
    pending: function () { return !!state.payload; },
    _composeAnswer: composeAnswer,
  };
})();
