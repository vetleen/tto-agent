"""Vendor the Lucide icon set for slide ``icon`` elements.

Downloads ``lucide-static@VERSION`` from the npm registry and writes, next to
this script:

* ``icons.json`` — ``{"version": ..., "icons": {name: {"svg": <inner SVG
  markup>, "tags": [...]}}, "aliases": {old_name: name}}``, built from the
  package's ``icon-nodes.json`` (each icon's SVG elements), ``tags.json``
  (search tags) and the old-name duplicates in ``icons/``. Minified.
* ``LICENSE.txt`` — Lucide's licence (ISC, plus the MIT notice for the icons
  derived from Feather), with the source on top.

Both this script and its output are committed; re-run it to move to a new
Lucide version (bump VERSION, then re-run and review the diff):

    .venv/Scripts/python chat/slides/assets/lucide/_download.py
"""
from __future__ import annotations

import io
import json
import re
import tarfile
import urllib.request
from html import escape
from pathlib import Path

VERSION = "1.93.0"
URL = f"https://registry.npmjs.org/lucide-static/-/lucide-static-{VERSION}.tgz"
HERE = Path(__file__).resolve().parent


def _element(tag: str, attrs: dict) -> str:
    parts = " ".join(f'{k}="{escape(str(v), quote=True)}"' for k, v in attrs.items())
    return f"<{tag} {parts}/>" if parts else f"<{tag}/>"


def main() -> None:
    req = urllib.request.Request(URL, headers={"User-Agent": "wilfred-vendor-lucide"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        nodes = json.load(tar.extractfile("package/icon-nodes.json"))
        tags = json.load(tar.extractfile("package/tags.json"))
        licence = tar.extractfile("package/LICENSE").read().decode("utf-8")
        svg_files = {
            m.name.rsplit("/", 1)[-1][:-4]: tar.extractfile(m).read().decode("utf-8")
            for m in tar.getmembers()
            if m.name.startswith("package/icons/") and m.name.endswith(".svg")
        }

    icons = {}
    for name in sorted(nodes):
        markup = "".join(_element(tag, attrs) for tag, attrs in nodes[name])
        icons[name] = {"svg": markup, "tags": tags.get(name, [])}

    # Lucide renames icons over time and ships the old name as a duplicate SVG
    # (e.g. alert-triangle = triangle-exclamation-point). Models often know the
    # old names, so map each one to its current icon by identical SVG content.
    def _body(svg: str) -> str:
        inner = svg[svg.index(">", svg.index("<svg")) + 1: svg.rindex("</svg>")]
        return re.sub(r"<!--.*?-->", "", inner, flags=re.S).strip()

    by_body = {}
    for name in sorted(nodes):
        if name in svg_files:
            by_body.setdefault(_body(svg_files[name]), name)
    aliases = {}
    for name, svg in sorted(svg_files.items()):
        if name not in nodes:
            target = by_body.get(_body(svg))
            if target:
                aliases[name] = target

    (HERE / "icons.json").write_text(
        json.dumps(
            {"version": VERSION, "icons": icons, "aliases": aliases},
            separators=(",", ":"), ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (HERE / "LICENSE.txt").write_text(
        f"Lucide icons {VERSION} are licensed under ISC (icons derived from Feather: MIT).\n"
        f"Source: {URL}\n\n{licence}",
        encoding="utf-8",
    )
    print(f"wrote {len(icons)} icons and {len(aliases)} old-name aliases (lucide-static {VERSION})")


if __name__ == "__main__":
    main()
