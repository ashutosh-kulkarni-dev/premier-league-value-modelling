"""Parsing FMInside pages for dynamic-potential ranges."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from value_wage.sources.fm_ranges import build_ranges, parse_player_html

DYNAMIC = (
    '<link rel="canonical" href="https://fminside.net/players/7-fm-26/12095306-sekou-kone" />'
    '<div class="player-hero-ratings" aria-label="Current ability 50. Potential ability dynamic.">'
    '<span class="card good dynamic" title="Potential between 60 and 75 (-75)"></span></div>'
    '<li><span class="card good dynamic" title="Potential between 65 and 80 (-8)"></span></li>'
)
EXACT = (
    '<link rel="canonical" href="https://fminside.net/players/7-fm-26/2000262919-luka-vukovi" />'
    '<div class="player-hero-ratings" aria-label="Current ability 70. Potential ability 82.">'
)


def test_dynamic_player_uses_first_range_after_hero() -> None:
    p = parse_player_html(DYNAMIC)
    assert p["kind"] == "dynamic" and (p["pa_lo"], p["pa_hi"]) == (60.0, 75.0)
    assert p["fmi_player_id"] == "12095306"


def test_exact_player_has_no_range() -> None:
    p = parse_player_html(EXACT)
    assert p["kind"] == "exact" and p["pa_exact"] == 82.0
    assert np.isnan(p["pa_lo"]) and np.isnan(p["pa_hi"])


def test_unknown_page_is_not_guessed() -> None:
    assert parse_player_html("<html></html>")["kind"] == "unknown"


def test_build_ranges_dedupes_and_tags_season(tmp_path: Path) -> None:
    (tmp_path / "a.html").write_text(DYNAMIC, encoding="utf-8")
    (tmp_path / "b.html").write_text(DYNAMIC, encoding="utf-8")
    (tmp_path / "c.html").write_text(EXACT, encoding="utf-8")
    df = build_ranges(sorted(tmp_path.glob("*.html")), "2025-26")
    assert len(df) == 2 and set(df["season"]) == {"2025-26"}
