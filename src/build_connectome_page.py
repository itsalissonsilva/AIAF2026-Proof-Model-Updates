"""Assemble the wiring-map artifact: index.html + tested.json + neighbourhood.json +
overview.json in artifacts/connectome/site/, plus preview.html (data inlined, for a
local look without a server)."""
from __future__ import annotations

import json

from common import ROOT

C = ROOT / "artifacts" / "connectome"
SITE = C / "site"


def clean(obj):
    """Tokens that are only part of a multi-byte character decode to U+FFFD; show them as ▯."""
    if isinstance(obj, str):
        return obj.replace("�", "▯")
    if isinstance(obj, list):
        return [clean(x) for x in obj]
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    return obj


def main() -> None:
    SITE.mkdir(exist_ok=True)
    data = {}
    tested = json.loads((C / "graph.json").read_text(encoding="utf-8"))
    tested["meta"].pop("thresholds", None)
    data["tested"] = clean(tested)
    for name in ("neighbourhood", "overview"):
        p = C / f"{name}.json"
        if p.exists():
            data[name] = clean(json.loads(p.read_text(encoding="utf-8")))
    for name, d in data.items():
        (SITE / f"{name}.json").write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    page = (C / "page_template.html").read_text(encoding="utf-8")
    assert "�" not in page
    (SITE / "index.html").write_text(page, encoding="utf-8")
    inline = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<" + "\\" + "/")
    (C / "preview.html").write_text(page.replace("<script>\n{", f"<script>window.__DATA={inline};</script>\n<script>\n{{", 1), encoding="utf-8")
    print({k: len(json.dumps(v)) for k, v in data.items()})


if __name__ == "__main__":
    main()
