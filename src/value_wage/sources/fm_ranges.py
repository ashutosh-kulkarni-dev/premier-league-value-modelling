"""Potential-ability ranges for FMInside "dynamic potential" players.

FMInside shows an exact potential (PA) for some players and a *dynamic* one for the rest,
published only as a range ("Potential between 65 and 80"). The scraper stores the dynamic
case as NaN. This module reads the saved HTML pages and recovers the range so the potential of
those players can be included.

Rules:
- Exact-number players are never touched (kind == "exact", no range).
- Only players whose hero block says "Potential ability dynamic" get a range, taken from the
  first "Potential between A and B" text after the hero block (the player's own rating, not the
  related-players list further down the page).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

_HERO = re.compile(r'class="player-hero-ratings"[^>]*aria-label="([^"]*)"', re.IGNORECASE)
_RANGE = re.compile(r"Potential between (\d+) and (\d+)", re.IGNORECASE)
_FIXED = re.compile(r"Potential ability (\d+)", re.IGNORECASE)
_LINK_TAG = re.compile(r"<link\b[^>]*>", re.IGNORECASE)
_HREF = re.compile(r'href="([^"]+)"', re.IGNORECASE)
_ID_IN_URL = re.compile(r"/(\d+)-[^/]*$")


def _canonical_id(text: str) -> str | None:
    for tag in _LINK_TAG.findall(text):
        if re.search(r'rel="canonical"', tag, re.IGNORECASE):
            href = _HREF.search(tag)
            if href:
                m = _ID_IN_URL.search(href.group(1).rstrip("/"))
                if m:
                    return m.group(1)
    return None


def parse_player_html(text: str) -> dict[str, Any]:
    """Parse one FMInside player page into {fmi_player_id, kind, pa_exact, pa_lo, pa_hi}.

    kind is one of: "exact", "dynamic" (range found), "dynamic_no_range", "unknown".
    """
    out: dict[str, Any] = {
        "fmi_player_id": _canonical_id(text),
        "kind": "unknown",
        "pa_exact": float("nan"),
        "pa_lo": float("nan"),
        "pa_hi": float("nan"),
    }
    hero = _HERO.search(text)
    if not hero:
        return out
    label = hero.group(1)
    if re.search(r"Potential ability dynamic", label, re.IGNORECASE):
        r = _RANGE.search(text, hero.end())
        if r:
            lo, hi = int(r.group(1)), int(r.group(2))
            if 0 < lo <= hi <= 200:
                out.update(kind="dynamic", pa_lo=float(lo), pa_hi=float(hi))
                return out
        out["kind"] = "dynamic_no_range"
        return out
    fixed = _FIXED.search(label)
    if fixed:
        out.update(kind="exact", pa_exact=float(fixed.group(1)))
    return out


def build_ranges(html_files: Iterable[Path], season: str) -> pd.DataFrame:
    """Parse many saved pages into one row per player for `season`."""
    rows: list[dict[str, Any]] = []
    for path in html_files:
        parsed = parse_player_html(path.read_text(encoding="utf-8", errors="ignore"))
        if parsed["fmi_player_id"] is None:
            continue
        parsed["season"] = season
        rows.append(parsed)
    df = pd.DataFrame(
        rows, columns=["fmi_player_id", "season", "kind", "pa_exact", "pa_lo", "pa_hi"]
    )
    return df.drop_duplicates(subset=["fmi_player_id", "season"], keep="first").reset_index(
        drop=True
    )
