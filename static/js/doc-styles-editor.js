/*
 * Document styles editor (canvas → Word/PDF export look).
 *
 * Shared by Org settings (scope "org": edits the organization's styles) and
 * personal Settings (scope "user": the member's own overrides on top of the
 * org's — the server stores only the fields that differ, and "Reset to
 * organization default" drops them all plus the personal logo).
 *
 * Markup: templates/accounts/_doc_styles_section.html + _doc_styles_modals.html.
 * Config: a json_script block with id "doc-styles-config" (built by
 * accounts.views.settings._doc_styles_context).
 */
(function () {
  'use strict';

  var cfgEl = document.getElementById('doc-styles-config');
  var section = document.querySelector('[data-doc-styles]');
  if (!cfgEl || !section) return;
  var cfg = JSON.parse(cfgEl.textContent);
  var isUser = cfg.scope === 'user';
  var urls = cfg.urls || {};
  var csrf = document.querySelector('meta[name="csrf-token"]')?.getAttribute('content');
  var state = cfg.styles || {};
  var orgStyles = cfg.org_styles || {};
  var orgFonts = cfg.org_fonts || [];
  var userFonts = cfg.user_fonts || [];
  var ownLogoUrl = cfg.own_logo_url || '';
  var orgLogoUrl = cfg.org_logo_url || '';

  var bodyFontSel = document.getElementById('style-body-font');
  var headingFontSel = document.getElementById('style-heading-font');
  var headerFontSel = document.getElementById('style-header-font');
  var footerFontSel = document.getElementById('style-footer-font');
  var fontSelects = [bodyFontSel, headingFontSel, headerFontSel, footerFontSel];
  var bodySizeInput = document.getElementById('style-body-size');
  // Colour inputs live both inline and inside the Table/Header/Footer modals.
  var colorTextInputs = document.querySelectorAll('input[data-style-color]');
  var borderStyleSel = document.getElementById('style-table-border-style');
  var bandedToggle = document.getElementById('style-table-banded');

  var HEX_RE = /^#[0-9A-Fa-f]{6}$/;
  var FONT_RE = /^[A-Za-z0-9 \-]+$/;

  // Select the stored font; if it isn't an offered option (a custom value),
  // inject it as a selected option ahead of "Custom…".
  function ensureOption(sel, value) {
    var match = Array.prototype.filter.call(sel.options, function (o) { return o.value === value; })[0];
    if (match) { sel.value = value; return; }
    var opt = document.createElement('option');
    opt.value = value;
    opt.textContent = value + ' (custom)';
    sel.insertBefore(opt, sel.querySelector('option[value="__custom__"]'));
    sel.value = value;
  }
  function syncFontSelects() {
    ensureOption(bodyFontSel, state.body_font);
    ensureOption(headingFontSel, state.heading_font);
    ensureOption(headerFontSel, state.header_font);
    ensureOption(footerFontSel, state.footer_font);
  }
  syncFontSelects();
  borderStyleSel.value = state.table_border_style;

  function checkedLogoPosition() {
    return (document.querySelector('input[name="logo-position"]:checked') || {}).value || 'none';
  }

  function collect() {
    return {
      body_font: state.body_font,
      heading_font: state.heading_font,
      body_size: parseInt(bodySizeInput.value, 10),
      heading_color: document.getElementById('style-heading-color-text').value.trim(),
      body_color: document.getElementById('style-body-color-text').value.trim(),
      accent_color: document.getElementById('style-accent-color-text').value.trim(),
      table_border_style: borderStyleSel.value,
      table_border_color: document.getElementById('style-table-border-color-text').value.trim(),
      table_banded: bandedToggle.checked,
      header_text: document.getElementById('style-header-text').value,
      header_font: state.header_font,
      header_size: parseInt(document.getElementById('style-header-size').value, 10),
      header_color: document.getElementById('style-header-color-text').value.trim(),
      header_bold: document.getElementById('style-header-bold').checked,
      header_italic: document.getElementById('style-header-italic').checked,
      footer_text: document.getElementById('style-footer-text').value,
      footer_font: state.footer_font,
      footer_size: parseInt(document.getElementById('style-footer-size').value, 10),
      footer_color: document.getElementById('style-footer-color-text').value.trim(),
      footer_bold: document.getElementById('style-footer-bold').checked,
      footer_italic: document.getElementById('style-footer-italic').checked,
      footer_page_numbers: document.getElementById('style-footer-page-numbers').checked,
      header_logo_position: checkedLogoPosition(),
    };
  }

  // --- Personal scope: "Customized" status + one reset ----------------------
  var statusEl = document.getElementById('ds-override-status');
  var resetBtn = document.getElementById('ds-reset-btn');
  var fieldLabels = cfg.field_labels || {};

  function customizedLabels() {
    var seen = {};
    var out = [];
    Object.keys(fieldLabels).forEach(function (key) {
      if (state[key] === orgStyles[key]) return;
      var label = fieldLabels[key];
      if (!seen[label]) { seen[label] = true; out.push(label); }
    });
    if (ownLogoUrl && !seen.Logo) out.push('Logo');
    return out;
  }
  function renderOverrideStatus() {
    if (!isUser || !statusEl) return;
    var labels = customizedLabels();
    if (labels.length) {
      statusEl.textContent = 'Customized: ' + labels.join(', ') + '.';
    } else {
      statusEl.textContent = 'Using ' + cfg.default_label + '.';
    }
    if (resetBtn) resetBtn.classList.toggle('hidden', !labels.length);
  }
  renderOverrideStatus();

  if (resetBtn) {
    resetBtn.addEventListener('click', function () {
      if (!confirm('Reset all your document styles to ' + cfg.default_label + '? Your own logo is removed too; uploaded fonts stay available.')) return;
      resetBtn.disabled = true;
      fetch(urls.reset, {
        method: 'POST',
        headers: { 'X-CSRFToken': csrf },
        credentials: 'same-origin',
      }).then(function (r) { return r.json(); }).then(function (data) {
        if (data.error) { alert(data.error); resetBtn.disabled = false; return; }
        // Every input is server-rendered from the effective styles: reload.
        window.location.hash = section.id;
        window.location.reload();
      }).catch(function () { alert('Could not reset your styles.'); resetBtn.disabled = false; });
    });
  }

  function save() {
    fetch(urls.save, {
      method: 'POST',
      headers: { 'X-CSRFToken': csrf, 'Content-Type': 'application/json' },
      body: JSON.stringify(collect()),
      credentials: 'same-origin',
    }).then(function (r) { return r.json(); }).then(function (data) {
      if (data.error) { alert(data.error); return; }
      if (data.styles) { state = data.styles; }
      if (data.org_styles) { orgStyles = data.org_styles; }
      renderFontWarnings(data.font_notes);
      renderOverrideStatus();
    });
  }

  var warningsBox = document.getElementById('style-font-warnings');
  function renderFontWarnings(notes) {
    if (!warningsBox) return;
    if (!notes || !notes.length) { warningsBox.classList.add('hidden'); warningsBox.textContent = ''; return; }
    warningsBox.innerHTML = '';
    var head = document.createElement('div');
    head.className = 'font-medium text-heading mb-1';
    head.textContent = 'Heads up — PDF fonts';
    warningsBox.appendChild(head);
    notes.forEach(function (n) {
      var p = document.createElement('p');
      p.textContent = n.note;
      warningsBox.appendChild(p);
    });
    warningsBox.classList.remove('hidden');
  }

  // Body size
  bodySizeInput.addEventListener('change', function () {
    var v = parseInt(this.value, 10);
    if (isNaN(v) || v < 8) v = 8;
    if (v > 24) v = 24;
    this.value = v;
    save();
  });

  // Colour pickers <-> hex text inputs
  colorTextInputs.forEach(function (text) {
    var picker = document.getElementById(text.dataset.stylePicker);
    var key = text.dataset.styleColor;
    var allowBlank = (key === 'accent_color');
    text.addEventListener('change', function () {
      var v = this.value.trim();
      if (v === '' && allowBlank) { save(); return; }
      if (!HEX_RE.test(v)) {
        alert('Enter a hex colour like #1A1A1A.');
        this.value = state[key] || '';
        return;
      }
      this.value = v.toUpperCase();
      if (picker) picker.value = this.value;
      save();
    });
    if (picker) {
      picker.addEventListener('input', function () { text.value = this.value.toUpperCase(); });
      picker.addEventListener('change', function () {
        text.value = this.value.toUpperCase();
        save();
      });
    }
  });

  var accentClear = document.getElementById('style-accent-clear');
  if (accentClear) {
    accentClear.addEventListener('click', function () {
      document.getElementById('style-accent-color-text').value = '';
      save();
    });
  }

  borderStyleSel.addEventListener('change', save);
  bandedToggle.addEventListener('change', save);

  // Header & footer text / toggles
  ['style-header-text', 'style-header-bold', 'style-header-italic',
    'style-footer-text', 'style-footer-bold', 'style-footer-italic',
    'style-footer-page-numbers'].forEach(function (id) {
    document.getElementById(id).addEventListener('change', save);
  });

  // Header/footer sizes (clamp 6–24)
  ['style-header-size', 'style-footer-size'].forEach(function (id) {
    document.getElementById(id).addEventListener('change', function () {
      var v = parseInt(this.value, 10);
      if (isNaN(v) || v < 6) v = 6;
      if (v > 24) v = 24;
      this.value = v;
      save();
    });
  });

  // Settings modals (Table / Header / Footer)
  document.querySelectorAll('.settings-modal-open').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var m = document.getElementById(this.dataset.modal);
      if (m) m.classList.remove('hidden');
    });
  });
  document.querySelectorAll('.settings-modal').forEach(function (m) {
    m.querySelectorAll('.settings-modal-close').forEach(function (btn) {
      btn.addEventListener('click', function () { m.classList.add('hidden'); });
    });
    m.addEventListener('click', function (e) { if (e.target === m) m.classList.add('hidden'); });
  });

  // Font selects + custom-font modal
  var modal = document.getElementById('custom-font-modal');
  var customInput = document.getElementById('custom-font-input');
  var customError = document.getElementById('custom-font-error');
  var customApply = document.getElementById('custom-font-apply');
  var pendingSel = null;   // select that opened the modal
  var prevValue = null;    // value to revert to on cancel

  function openModal(sel) {
    pendingSel = sel;
    customInput.value = '';
    customError.classList.add('hidden');
    modal.classList.remove('hidden');
    customInput.focus();
  }
  function closeModal() { modal.classList.add('hidden'); pendingSel = null; }
  function cancelModal() {
    if (pendingSel) ensureOption(pendingSel, prevValue);
    closeModal();
  }

  fontSelects.forEach(function (sel) {
    sel.addEventListener('change', function () {
      var key = this.dataset.styleFont;
      if (this.value === '__custom__') {
        prevValue = state[key];
        openModal(this);
      } else {
        state[key] = this.value;
        save();
      }
    });
  });

  customApply.addEventListener('click', function () {
    var name = customInput.value.trim();
    if (!name || name.length > 64 || !FONT_RE.test(name)) {
      customError.textContent = 'Use letters, numbers, spaces and hyphens (max 64 characters).';
      customError.classList.remove('hidden');
      return;
    }
    ensureOption(pendingSel, name);
    state[pendingSel.dataset.styleFont] = name;
    closeModal();
    save();
  });

  modal.querySelectorAll('.custom-font-cancel').forEach(function (btn) {
    btn.addEventListener('click', cancelModal);
  });
  modal.addEventListener('click', function (e) { if (e.target === modal) cancelModal(); });

  // --- Uploaded fonts: upload / delete (PDF export) --------------------------
  // The list manages this scope's own fonts (org: the org's, user: the user's).
  // Pickers show uploaded groups first: Organization fonts, then Your fonts.
  var fontList = document.getElementById('ds-fonts-list');
  var fontEmpty = document.getElementById('ds-fonts-empty');
  var fontStatus = document.getElementById('ds-font-status');
  var fileInput = document.getElementById('ds-font-file');
  var uploadBtn = document.getElementById('ds-font-upload-btn');
  var uploadedClass = 'style-font-uploaded font-semibold text-fg-brand';

  function rebuildUploadedOptgroups() {
    var groups = [{ key: 'org', label: 'Organization fonts', fonts: orgFonts }];
    if (isUser) groups.push({ key: 'user', label: 'Your fonts', fonts: userFonts });
    fontSelects.forEach(function (sel) {
      if (!sel) return;
      sel.querySelectorAll('optgroup[data-font-group]').forEach(function (og) { og.remove(); });
      var anchor = sel.querySelector('optgroup:not([data-font-group])') || sel.querySelector('option[value="__custom__"]');
      groups.forEach(function (g) {
        if (!g.fonts.length) return;
        var og = document.createElement('optgroup');
        og.label = g.label;
        og.dataset.fontGroup = g.key;
        og.className = uploadedClass;
        g.fonts.forEach(function (f) {
          var o = document.createElement('option');
          o.value = f.family; o.textContent = f.family;
          og.appendChild(o);
        });
        sel.insertBefore(og, anchor);
      });
    });
  }

  function renderFontList(fonts) {
    if (!fontList) return;
    fontList.innerHTML = '';
    fonts.forEach(function (f) {
      var li = document.createElement('li');
      li.className = 'flex items-center justify-between gap-3 text-sm';
      li.dataset.familyNorm = f.family_norm;
      var span = document.createElement('span');
      span.className = 'text-heading';
      var faces = f.faces ? f.faces.length : 0;
      span.textContent = f.family + ' (' + faces + ' face' + (faces === 1 ? '' : 's') + ')';
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'ds-font-delete text-xs text-fg-danger hover:underline';
      btn.dataset.familyNorm = f.family_norm;
      btn.textContent = 'Remove';
      li.appendChild(span); li.appendChild(btn);
      fontList.appendChild(li);
    });
    if (fontEmpty) fontEmpty.classList.toggle('hidden', fonts.length > 0);
  }

  function syncUploadedFonts(fonts) {
    if (isUser) { userFonts = fonts; } else { orgFonts = fonts; }
    rebuildUploadedOptgroups();
    renderFontList(fonts);
    // Keep current selections valid after the optgroups change.
    syncFontSelects();
  }

  if (uploadBtn && fileInput) {
    uploadBtn.addEventListener('click', function () { fileInput.click(); });
    fileInput.addEventListener('change', function () {
      var file = this.files && this.files[0];
      if (!file) return;
      fontStatus.textContent = 'Uploading ' + file.name + '…';
      fontStatus.className = 'text-xs text-body';
      var fd = new FormData();
      fd.append('file', file);
      fetch(urls.font_upload, { method: 'POST', headers: { 'X-CSRFToken': csrf }, body: fd, credentials: 'same-origin' })
        .then(function (r) { return r.json(); })
        .then(function (data) {
          if (data.error) { fontStatus.textContent = data.error; fontStatus.className = 'text-xs text-fg-danger'; return; }
          fontStatus.textContent = 'Added.';
          fontStatus.className = 'text-xs text-fg-success';
          syncUploadedFonts(data.fonts || []);
        })
        .catch(function () { fontStatus.textContent = 'Upload failed.'; fontStatus.className = 'text-xs text-fg-danger'; })
        .finally(function () { fileInput.value = ''; });
    });
  }

  if (fontList) {
    fontList.addEventListener('click', function (e) {
      var btn = e.target.closest('.ds-font-delete');
      if (!btn) return;
      var fam = btn.dataset.familyNorm;
      if (!fam || !confirm('Remove this font? PDFs will fall back to a substitute.')) return;
      fetch(urls.font_delete, {
        method: 'POST',
        headers: { 'X-CSRFToken': csrf, 'Content-Type': 'application/json' },
        body: JSON.stringify({ family_norm: fam }),
        credentials: 'same-origin',
      }).then(function (r) { return r.json(); }).then(function (data) {
        if (data.error) { alert(data.error); return; }
        syncUploadedFonts(data.fonts || []);
      });
    });
  }

  // --- Logo: upload / remove + placement (document header) -------------------
  // Personal scope: your own logo replaces the org's in your exports; removing
  // it shows (and uses) the org's again.
  var logoPreview = document.getElementById('ds-logo-preview');
  var logoInput = document.getElementById('ds-logo-input');
  var logoUploadBtn = document.getElementById('ds-logo-upload-btn');
  var logoRemoveBtn = document.getElementById('ds-logo-remove-btn');
  var logoError = document.getElementById('ds-logo-error');
  var logoFieldset = document.getElementById('ds-logo-position');
  var logoSource = document.getElementById('ds-logo-source');

  function showLogoErr(msg) {
    if (!logoError) return;
    logoError.textContent = msg || '';
    logoError.classList.toggle('hidden', !msg);
  }
  function setLogoPosition(value) {
    var radio = document.querySelector('input[name="logo-position"][value="' + value + '"]');
    if (radio) radio.checked = true;
  }
  function showLogo(url) {
    if (!logoPreview) return;
    if (url) {
      var img = document.createElement('img');
      img.src = url;
      img.alt = 'Logo';
      img.className = 'max-h-12 w-auto object-contain';
      logoPreview.replaceChildren(img);
    } else {
      var span = document.createElement('span');
      span.className = 'text-xs text-body';
      span.textContent = 'None';
      logoPreview.replaceChildren(span);
    }
    if (logoSource) logoSource.classList.toggle('hidden', !!ownLogoUrl || !url);
  }

  // Persist placement whenever a radio changes.
  document.querySelectorAll('input[name="logo-position"]').forEach(function (radio) {
    radio.addEventListener('change', save);
  });

  if (logoUploadBtn && logoInput) {
    logoUploadBtn.addEventListener('click', function () { logoInput.click(); });
    logoInput.addEventListener('change', function () {
      var file = this.files && this.files[0];
      if (!file) return;
      showLogoErr('');
      logoUploadBtn.disabled = true;
      var fd = new FormData();
      fd.append('logo', file);
      fetch(urls.logo_upload, { method: 'POST', headers: { 'X-CSRFToken': csrf }, body: fd, credentials: 'same-origin' })
        .then(function (r) { return r.json().then(function (d) { return { ok: r.ok, d: d }; }); })
        .then(function (res) {
          if (!res.ok || res.d.error) { showLogoErr(res.d.error || 'Upload failed.'); return; }
          var sep = res.d.url.indexOf('?') === -1 ? '?' : '&';
          ownLogoUrl = res.d.url + sep + 't=' + Date.now();
          showLogo(ownLogoUrl);
          if (logoRemoveBtn) logoRemoveBtn.classList.remove('hidden');
          if (logoFieldset) logoFieldset.classList.remove('hidden');
          // Uploading a logo implies using it: default to the left when unplaced.
          if (checkedLogoPosition() === 'none') { setLogoPosition('left'); save(); } else { renderOverrideStatus(); }
        })
        .catch(function () { showLogoErr('Upload failed. Please try again.'); })
        .finally(function () { logoUploadBtn.disabled = false; logoInput.value = ''; });
    });
  }

  if (logoRemoveBtn) {
    logoRemoveBtn.addEventListener('click', function () {
      showLogoErr('');
      logoRemoveBtn.disabled = true;
      fetch(urls.logo_delete, { method: 'POST', headers: { 'X-CSRFToken': csrf }, credentials: 'same-origin' })
        .then(function (r) { return r.json(); }).then(function (d) {
          if (d.error) { showLogoErr(d.error); return; }
          ownLogoUrl = '';
          if (isUser && d.org_logo_url !== undefined) orgLogoUrl = d.org_logo_url;
          var fallback = isUser ? orgLogoUrl : '';
          showLogo(fallback);
          logoRemoveBtn.classList.add('hidden');
          if (fallback) {
            // The org's logo takes over in the same place.
            renderOverrideStatus();
            return;
          }
          // No logo left: reset placement so exports stop reserving a side.
          setLogoPosition('none');
          if (logoFieldset) logoFieldset.classList.add('hidden');
          save();
        })
        .catch(function () { showLogoErr('Could not remove the logo.'); })
        .finally(function () { logoRemoveBtn.disabled = false; });
    });
  }
})();
