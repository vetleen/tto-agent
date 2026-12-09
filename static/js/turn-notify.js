/* Reply-ready signals for the chat page: while the user is in another tab or
 * window, a finished turn badges the favicon and (if the user's setting allows)
 * plays a short chime. Coming back clears the badge.
 *
 * No timers: background tabs throttle them, so everything here is driven by the
 * caller's turn-end event and by visibilitychange / focus. The tab title is
 * deliberately left alone.
 */
(function () {
  "use strict";

  var config = { chimeSrc: "", badgeHref: "", soundEnabled: false };
  var chime = null;
  var badged = false;

  function isAway() {
    return document.hidden || !document.hasFocus();
  }

  function iconLinks() {
    return Array.prototype.slice.call(document.querySelectorAll('link[rel~="icon"]'));
  }

  function showBadge() {
    if (badged || !config.badgeHref) return;
    iconLinks().forEach(function (link) {
      link.dataset.wfIconHref = link.getAttribute("href") || "";
      link.dataset.wfIconType = link.getAttribute("type") || "";
      link.setAttribute("type", "image/svg+xml");
      link.setAttribute("href", config.badgeHref);
    });
    badged = true;
  }

  function clear() {
    if (!badged) return;
    iconLinks().forEach(function (link) {
      if (link.dataset.wfIconHref === undefined) return;
      if (link.dataset.wfIconType) link.setAttribute("type", link.dataset.wfIconType);
      else link.removeAttribute("type");
      link.setAttribute("href", link.dataset.wfIconHref);
      delete link.dataset.wfIconHref;
      delete link.dataset.wfIconType;
    });
    badged = false;
  }

  function playChime() {
    if (!config.soundEnabled || !chime) return;
    try {
      chime.currentTime = 0;
      var played = chime.play();
      // Rejected when the page has had no user gesture yet (e.g. after an
      // automatic reload): the badge still shows.
      if (played && played.catch) played.catch(function () {});
    } catch (e) { /* never break the turn over a sound */ }
  }

  function notify() {
    if (!isAway()) return false;
    showBadge();
    playChime();
    return true;
  }

  function init(options) {
    options = options || {};
    config.chimeSrc = options.chimeSrc || "";
    config.badgeHref = options.badgeHref || "";
    config.soundEnabled = !!options.soundEnabled;
    if (config.soundEnabled && config.chimeSrc && window.Audio) {
      chime = new Audio(config.chimeSrc);
      chime.preload = "auto";
    }
    document.addEventListener("visibilitychange", function () {
      if (!document.hidden && document.hasFocus()) clear();
    });
    window.addEventListener("focus", clear);
  }

  window.WilfredTurnNotify = { init: init, notify: notify, clear: clear };
})();
