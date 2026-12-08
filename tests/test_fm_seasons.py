"""Per-season FM integration: season-specific values, no cross-season fill, safe matching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from value_wage.sources.fm_seasons import SEASON_FILES, attach_fm_seasons

BASE_COLS = ["fmi_player_id", "name", "age", "current_ability", "potential", "wage_pw",
             "contract_until", "pace"]  # fmt: skip


def _write(raw: Path, tmp_ranges: pd.DataFrame | None = None) -> Path | None:
    f24 = pd.DataFrame(
        [
            ["1", "Alan Smith", 25, 70.0, 80.0, 1000.0, "2026-06-30", 70.0],
            ["2", "Bo Jones", 22, 60.0, np.nan, 500.0, "2025-06-30", 65.0],  # dynamic potential
            ["3", "Departed Player", 30, 66.0, 66.0, 800.0, "2024-06-30", 60.0],
        ],
        columns=BASE_COLS,
    )
    f25 = pd.DataFrame(
        [["1", "Alan Smith", 26, 1100.0, 71.0], ["2", "Bo Jones", 23, 550.0, 66.0]],
        columns=["fmi_player_id", "name", "age", "wage_pw", "pace"],
    )
    f26 = pd.DataFrame(
        [
            ["1", "Alan Smith", 27, 74.0, 78.0, 2000.0, "2029-06-30", 72.0],
            ["2", "Bo Jones", 24, 64.0, np.nan, 900.0, "2028-06-30", 68.0],
        ],
        columns=BASE_COLS,
    )
    f24.to_parquet(raw / SEASON_FILES["2023-24"])
    f25.to_parquet(raw / SEASON_FILES["2024-25"])
    f26.to_parquet(raw / SEASON_FILES["2025-26"])
    if tmp_ranges is None:
        return None
    path = raw / "ranges.parquet"
    tmp_ranges.to_parquet(path)
    return path


def _master() -> pd.DataFrame:
    rows = []
    for season in ("2023-24", "2024-25", "2025-26"):
        rows.append({"season": season, "player": "Alan Smith", "fmi_player_id": "1"})
        rows.append({"season": season, "player": "Bo Jones", "fmi_player_id": "2"})
    # no FM id (departed before FM26): only in 2023-24
    rows.append({"season": "2023-24", "player": "Departed Player", "fmi_player_id": None})
    df = pd.DataFrame(rows)
    # the raw master carries FM26 values in every season; they must be replaced
    df["current_ability"] = 74.0
    df["wage_pw"] = 2000.0
    df["contract_until"] = "2029-06-30"
    return df


RANGES = pd.DataFrame(
    [
        ["2", "2023-24", "dynamic", np.nan, 60.0, 80.0],
        ["2", "2025-26", "dynamic", np.nan, 70.0, 90.0],
        ["1", "2023-24", "exact", 80.0, np.nan, np.nan],
    ],
    columns=["fmi_player_id", "season", "kind", "pa_exact", "pa_lo", "pa_hi"],
)


def test_values_are_season_specific_not_fm26_everywhere(tmp_path: Path) -> None:
    ranges = _write(tmp_path, RANGES)
    out, _ = attach_fm_seasons(_master(), tmp_path, ranges)
    a = out[out["player"] == "Alan Smith"].set_index("season")
    assert a.loc["2023-24", "wage_pw"] == 1000.0
    assert a.loc["2024-25", "wage_pw"] == 1100.0
    assert a.loc["2025-26", "wage_pw"] == 2000.0
    assert a.loc["2023-24", "current_ability"] == 70.0
    assert a.loc["2023-24", "contract_until"] == "2026-06-30"
    assert a.loc["2025-26", "contract_until"] == "2029-06-30"


def test_no_contract_for_fm25_season(tmp_path: Path) -> None:
    ranges = _write(tmp_path, RANGES)
    out, _ = attach_fm_seasons(_master(), tmp_path, ranges)
    s = out[out["season"] == "2024-25"]
    assert s["contract_until"].isna().all()


def test_fm25_ratings_are_neighbour_midpoint_and_flagged(tmp_path: Path) -> None:
    ranges = _write(tmp_path, RANGES)
    out, _ = attach_fm_seasons(_master(), tmp_path, ranges)
    a = out[(out["player"] == "Alan Smith") & (out["season"] == "2024-25")].iloc[0]
    assert a["current_ability"] == 72.0  # (70 + 74) / 2
    assert a["ca_source"] == "both"
    off, _ = attach_fm_seasons(_master(), tmp_path, ranges, impute_fm25_ratings=False)
    a2 = off[(off["player"] == "Alan Smith") & (off["season"] == "2024-25")].iloc[0]
    assert np.isnan(a2["current_ability"]) and a2["ca_source"] == "none"
    assert a2["wage_pw"] == 1100.0  # wage still comes from the FM25 export


def test_no_cross_season_fill(tmp_path: Path) -> None:
    ranges = _write(tmp_path, RANGES)
    m = _master()
    # a 2025-26 row for a player that has no FM26 record must be blank, not FM24-filled
    extra = pd.DataFrame([{"season": "2025-26", "player": "Departed Player", "fmi_player_id": "3"}])
    out, rep = attach_fm_seasons(pd.concat([m, extra], ignore_index=True), tmp_path, ranges)
    row = out[(out["player"] == "Departed Player") & (out["season"] == "2025-26")].iloc[0]
    assert np.isnan(row["current_ability"]) and np.isnan(row["wage_pw"])
    assert rep.unmatched["2025-26"] == 1


def test_dynamic_potential_only_fills_range_players(tmp_path: Path) -> None:
    ranges = _write(tmp_path, RANGES)
    out, _ = attach_fm_seasons(_master(), tmp_path, ranges)
    bo = out[out["player"] == "Bo Jones"].set_index("season")
    assert bo.loc["2023-24", "potential"] == 70.0  # midpoint of 60-80
    assert bo.loc["2023-24", "potential_is_dynamic"] == 1.0
    assert bo.loc["2025-26", "potential"] == 80.0  # midpoint of 70-90
    al = out[out["player"] == "Alan Smith"].set_index("season")
    assert al.loc["2023-24", "potential"] == 80.0  # exact value untouched
    assert al.loc["2023-24", "potential_is_dynamic"] == 0.0


def test_missing_ranges_file_leaves_dynamic_potential_blank(tmp_path: Path) -> None:
    _write(tmp_path, None)
    out, _ = attach_fm_seasons(_master(), tmp_path, None)
    bo = out[(out["player"] == "Bo Jones") & (out["season"] == "2023-24")].iloc[0]
    assert np.isnan(bo["potential"])


def test_name_match_recovers_unique_and_skips_ambiguous(tmp_path: Path) -> None:
    ranges = _write(tmp_path, RANGES)
    out, rep = attach_fm_seasons(_master(), tmp_path, ranges)
    d = out[out["player"] == "Departed Player"].iloc[0]
    assert d["fm_match"] == "name" and d["current_ability"] == 66.0
    assert rep.by_name["2023-24"] == 1

    # two FM records with the same name -> ambiguous -> stays unmatched
    f24 = pd.read_parquet(tmp_path / SEASON_FILES["2023-24"])
    dup = pd.concat(
        [
            f24,
            pd.DataFrame(
                [["9", "Departed Player", 29, 50.0, 55.0, 100.0, "2024-06-30", 50.0]],
                columns=BASE_COLS,
            ),
        ]
    )
    dup.to_parquet(tmp_path / SEASON_FILES["2023-24"])
    out2, rep2 = attach_fm_seasons(_master(), tmp_path, ranges)
    d2 = out2[out2["player"] == "Departed Player"].iloc[0]
    assert d2["fm_match"] == "none" and np.isnan(d2["current_ability"])
    assert rep2.ambiguous["2023-24"] == 1


def test_row_count_and_keys_preserved(tmp_path: Path) -> None:
    ranges = _write(tmp_path, RANGES)
    m = _master()
    out, _ = attach_fm_seasons(m, tmp_path, ranges)
    assert len(out) == len(m)
    assert list(out["player"]) == list(m["player"])
