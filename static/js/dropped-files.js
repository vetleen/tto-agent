// Dropped folders: turns a drop's DataTransfer into a flat list of Files,
// walking any dropped folder at every level (our upload targets are flat, so
// folder names are not kept).
//
//   var pending = window.collectDroppedFiles(e.dataTransfer, maxFiles);
//   if (!pending) { /* no entries API: use e.dataTransfer.files */ }
//   else pending.then(function (res) { res.files; res.hadFolder; });
//
// Must be called synchronously inside the drop handler: the DataTransfer is
// emptied once the handler returns. The walk stops a little past `maxFiles`
// (one extra file, so the caller can still tell the drop was over its limit).
(function () {
  "use strict";

  // OS and Office droppings that ride along in any folder — skipped silently
  // rather than reported as unsupported files. Only applied inside folders: a
  // file the user dropped by hand is theirs to be told about.
  function isJunkFile(name) {
    return name.charAt(0) === "." || name.indexOf("~$") === 0 ||
      /^(thumbs\.db|desktop\.ini)$/i.test(name);
  }

  function readAllEntries(reader) {
    // readEntries returns results in batches (100 in Chrome) until empty.
    return new Promise(function (resolve, reject) {
      var all = [];
      (function next() {
        reader.readEntries(function (batch) {
          if (!batch.length) return resolve(all);
          all = all.concat(Array.prototype.slice.call(batch));
          next();
        }, reject);
      })();
    });
  }

  function entryFile(entry) {
    return new Promise(function (resolve, reject) { entry.file(resolve, reject); });
  }

  async function walk(entries, maxFiles) {
    var files = [];
    var queue = entries.map(function (en) { return { entry: en, nested: false }; });
    while (queue.length && files.length <= maxFiles) {
      var item = queue.shift();
      if (item.entry.isDirectory) {
        var children = await readAllEntries(item.entry.createReader());
        children.sort(function (a, b) { return a.name.localeCompare(b.name); });
        for (var i = 0; i < children.length; i++) queue.push({ entry: children[i], nested: true });
      } else if (item.entry.isFile) {
        if (item.nested && isJunkFile(item.entry.name)) continue;
        files.push(await entryFile(item.entry));
      }
    }
    return files;
  }

  window.collectDroppedFiles = function (dataTransfer, maxFiles) {
    var items = dataTransfer && dataTransfer.items;
    if (!items || !items.length || typeof items[0].webkitGetAsEntry !== "function") return null;
    var entries = [];
    for (var i = 0; i < items.length; i++) {
      if (items[i].kind !== "file") continue;
      var entry = items[i].webkitGetAsEntry();
      if (entry) entries.push(entry);
    }
    if (!entries.length) return null;
    var hadFolder = entries.some(function (en) { return en.isDirectory; });
    var limit = typeof maxFiles === "number" ? maxFiles : Infinity;
    return walk(entries, limit).then(function (files) {
      return { files: files, hadFolder: hadFolder };
    });
  };
})();
