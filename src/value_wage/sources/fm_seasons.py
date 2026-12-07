"""Per-season Football Manager data, attached to the FM/Understat master.

Why this exists
---------------
The raw master (`master_fm26_pl.parquet`) joins every Understat season to the *FM26* player
record, so a player's attributes, current ability, potential, wage and contract date were
identical in 2023-24, 2024-25 and 2025-26. That repeats the same wage label (and the same FM
features) in train and test, and gives older seasons attributes from a later game edition.

This module replaces those columns with each season's own FM record:

    2023-24  FM24 scrape         (fm24_scrape_2023_24.parquet)
    2024-25  FM24 in-game export (fm24_html_2024_25.parquet; attributes + wage only)
    2025-26  FM26 scrape         (fm26_full_2025_26.parquet)

Rules
-----
* No cross-season filling. A row with no record in its season's file gets NaN FM columns.
  The one exception is 2024-25 current ability / potential, which FM does not provide (the
  FM25 game was never released): they are the midpoint of that player's FM24 and FM26 values,
  flagged in `ca_source`/`pa_source`, and switchable off with `impute_fm25_ratings=False`.
* Potential: FMInside publishes only a range for "dynamic potential" players. For those players
  only, the midpoint of the range fills the missing potential and `potential_is_dynamic` = 1.
  Players with an exact potential are never altered.
* Matching: by FM id where the master has one, otherwise by unique normalised name
  (exact, then token-subset with >=2 shared tokens). Ambiguous names stay unmatched.
* Contract dates exist only for 2023-24 (FM24) and 2025-26 (FM26). 2024-25 has none.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from value_wage.sources.transfermarkt_kaggle import _name_tokens, _normalise_name

SEASON_FILES: dict[str, str] = {
    "2023-24": "fm24_scrape_2023_24.parquet",
    "2024-25": "fm24_html_2024_25.parquet",
    "2025-26": "fm26_full_2025_26.parquet",
}
FM25_SEASON = "2024-25"

ATTRIBUTE_COLS: tuple[str, ...] = (
    "crossing", "dribbling", "finishing", "first_touch", "heading", "long_shots", "marking",
    "passing", "tackling", "technique", "aggression", "anticipation", "bravery", "composure",
    "concentration", "decisions", "determination", "flair", "leadership", "off_the_ball",
    "positioning", "teamwork", "vision", "work_rate", "acceleration", "agility", "balance",
    "jumping_reach", "natural_fitness", "pace", "stamina", "strength", "corners",
    "free_kick_taking", "long_throws", "penalty_taking", "aerial_reach", "command_of_area",
    "communication", "eccentricity", "handling", "kicking", "one_on_ones", "reflexes",
    "rushing_out", "throwing", "punching_tendency",
)  # fmt: skip
RATING_COLS: tuple[str, ...] = ("current_ability", "potential")
SEASON_COLS: tuple[str, ...] = (*ATTRIBUTE_COLS, *RATING_COLS, "wage_pw", "contract_until")
FLAG_COLS: tuple[str, ...] = ("potential_is_dynamic", "ca_source", "pa_source", "fm_match")


@dataclass
class FMSeasonReport:
    """Match diagnostics, printed by the CLI."""

    rows: dict[str, int] = field(default_factory=dict)
    by_id: dict[str, int] = field(default_factory=dict)
    by_name: dict[str, int] = field(default_factory=dict)
    unmatched: dict[str, int] = field(default_factory=dict)
    ambiguous: dict[str, int] = field(default_factory=dict)
    dynamic_filled: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        lines = ["per-season FM match (rows | by id | by name | unmatched | ambiguous):"]
        for s in sorted(self.rows):
            lines.append(
                f"  {s}: {self.rows[s]} | {self.by_id.get(s, 0)} | {self.by_name.get(s, 0)} | "
                f"{self.unmatched.get(s, 0)} | {self.ambiguous.get(s, 0)}"
                f"   (dynamic potential filled: {self.dynamic_filled.get(s, 0)})"
            )
        return "\n".join(lines)


def _id_str(s: pd.Series) -> pd.Series:
    """FM ids as clean strings ('123', never '123.0')."""
    num = pd.to_numeric(s, errors="coerce")
    return num.astype("Int64").astype("string")


def _fill_dynamic_potential(
    frame: pd.DataFrame, ranges: pd.DataFrame | None, season: str
) -> tuple[pd.DataFrame, int]:
    """Fill NaN potential with the range midpoint for dynamic players only."""
    out = frame.copy()
    out["potential_is_dynamic"] = np.where(out["potential"].notna(), 0.0, np.nan)
    if ranges is None or ranges.empty:
        return out, 0
    r = ranges[(ranges["season"] == season) & (ranges["kind"] == "dynamic")].copy()
    r["fmi_player_id"] = r["fmi_player_id"].astype(str)
    mid = dict(zip(r["fmi_player_id"], (r["pa_lo"] + r["pa_hi"]) / 2.0, strict=True))
    need = out["potential"].isna() & out["fmi_player_id"].isin(mid)
    out.loc[need, "potential"] = out.loc[need, "fmi_player_id"].map(mid).astype(float)
    out.loc[need, "potential_is_dynamic"] = 1.0
    return out, int(need.sum())


def load_season_frames(
    raw_dir: Path,
    ranges_path: Path | None = None,
    *,
    impute_fm25_ratings: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Read the three FM files into aligned per-season frames.

    Returns ({season: frame}, {season: n_dynamic_potential_filled}).
    Each frame has: fmi_player_id (str), name, SEASON_COLS, potential_is_dynamic,
    ca_source, pa_source.
    """
    ranges = (
        pd.read_parquet(ranges_path) if ranges_path is not None and ranges_path.exists() else None
    )
    frames: dict[str, pd.DataFrame] = {}
    filled: dict[str, int] = {}

    for season in ("2023-24", "2025-26"):
        df = pd.read_parquet(raw_dir / SEASON_FILES[season])
        df["fmi_player_id"] = _id_str(df["fmi_player_id"])
        df = df.dropna(subset=["fmi_player_id"]).drop_duplicates("fmi_player_id")
        df, n = _fill_dynamic_potential(df, ranges, season)
        filled[season] = n
        df["ca_source"] = "own"
        df["pa_source"] = "own"
        frames[season] = df

    # 2024-25: attributes + wage from the FM24 in-game export; ratings from neighbours.
    f25 = pd.read_parquet(raw_dir / SEASON_FILES[FM25_SEASON])
    f25["fmi_player_id"] = _id_str(f25["fmi_player_id"])
    f25 = f25.dropna(subset=["fmi_player_id"]).drop_duplicates("fmi_player_id").copy()
    prev = frames["2023-24"].set_index("fmi_player_id")
    nxt = frames["2025-26"].set_index("fmi_player_id")
    ids = f25["fmi_player_id"]

    def _mid(col: str) -> tuple[pd.Series, pd.Series]:
        a = ids.map(prev[col]) if col in prev else pd.Series(np.nan, index=f25.index)
        b = ids.map(nxt[col]) if col in nxt else pd.Series(np.nan, index=f25.index)
        a, b = a.astype(float), b.astype(float)
        value = pd.concat([a, b], axis=1).mean(axis=1, skipna=True)
        src = pd.Series(
            np.select(
                [a.notna() & b.notna(), a.notna(), b.notna()], ["both", "prev", "next"], "none"
            ),
            index=f25.index,
        )
        return value, src

    if impute_fm25_ratings:
        f25["current_ability"], f25["ca_source"] = _mid("current_ability")
        f25["potential"], f25["pa_source"] = _mid("potential")
        dyn_prev = ids.map(prev["potential_is_dynamic"]).astype(float)
        dyn_next = ids.map(nxt["potential_is_dynamic"]).astype(float)
        f25["potential_is_dynamic"] = pd.concat([dyn_prev, dyn_next], axis=1).max(
            axis=1, skipna=True
        )
        f25.loc[f25["potential"].isna(), "potential_is_dynamic"] = np.nan
    else:
        f25["current_ability"] = np.nan
        f25["potential"] = np.nan
        f25["potential_is_dynamic"] = np.nan
        f25["ca_source"] = "none"
        f25["pa_source"] = "none"
    f25["contract_until"] = pd.NA  # the FM24 in-game export carries no contract date
    filled[FM25_SEASON] = 0
    frames[FM25_SEASON] = f25

    keep = [
        "fmi_player_id",
        "name",
        "age",
        *SEASON_COLS,
        "potential_is_dynamic",
        "ca_source",
        "pa_source",
    ]
    for s, df in frames.items():
        for c in keep:
            if c not in df.columns:
                df[c] = np.nan
        frames[s] = df[keep].reset_index(drop=True)
    return frames, filled


def _match_by_name(
    names: pd.Series, season_frame: pd.DataFrame, claimed: set[str]
) -> tuple[dict[int, str], int]:
    """Unique-name match of master rows (index -> fm id). Returns (matches, n_ambiguous)."""
    fm = season_frame[~season_frame["fmi_player_id"].isin(claimed)].copy()
    fm["_n"] = fm["name"].map(_normalise_name)
    fm["_t"] = fm["name"].map(lambda s: _name_tokens(_normalise_name(s)))
    exact: dict[str, list[str]] = {}
    for fid, n in zip(fm["fmi_player_id"], fm["_n"], strict=True):
        exact.setdefault(n, []).append(fid)
    fm_tokens = list(zip(fm["fmi_player_id"], fm["_t"], strict=True))

    out: dict[int, str] = {}
    ambiguous = 0
    for idx, raw in zip(names.index.tolist(), names.tolist(), strict=True):
        n = _normalise_name(raw)
        if not n:
            continue
        cands = exact.get(n, [])
        if not cands:
            ut = _name_tokens(n)
            cands = [
                fid
                for fid, t in fm_tokens
                if t and len(ut & t) >= 2 and (ut == t or ut <= t or t <= ut)
            ]
        if len(cands) == 1:
            out[int(idx)] = cands[0]
        elif len(cands) > 1:
            ambiguous += 1
    return out, ambiguous


def attach_fm_seasons(
    master: pd.DataFrame,
    raw_dir: Path,
    ranges_path: Path | None = None,
    *,
    impute_fm25_ratings: bool = True,
) -> tuple[pd.DataFrame, FMSeasonReport]:
    """Replace the master's FM columns with each season's own FM record."""
    frames, filled = load_season_frames(
        raw_dir, ranges_path, impute_fm25_ratings=impute_fm25_ratings
    )
    out = master.copy()
    out["_row_id"] = np.arange(len(out))
    master_ids = (
        _id_str(out["fmi_player_id"])
        if "fmi_player_id" in out
        else pd.Series(pd.NA, index=out.index, dtype="string")
    )
    report = FMSeasonReport()

    for c in SEASON_COLS:
        if c not in out.columns:
            out[c] = np.nan
    for c in ("potential_is_dynamic",):
        out[c] = np.nan
    out["ca_source"] = "none"
    out["pa_source"] = "none"
    out["fm_match"] = "none"
    out["fm_age"] = np.nan
    out["contract_until"] = out["contract_until"].astype(object)

    for season, sf in frames.items():
        rows = out.index[out["season"] == season]
        report.rows[season] = len(rows)
        report.dynamic_filled[season] = filled.get(season, 0)
        in_file = set(sf["fmi_player_id"])

        by_id = {
            i: master_ids[i] for i in rows if pd.notna(master_ids[i]) and master_ids[i] in in_file
        }
        claimed = set(by_id.values())
        no_id = [i for i in rows if pd.isna(master_ids[i])]
        by_name, n_amb = _match_by_name(out.loc[no_id, "player"], sf, claimed)

        link = {**by_id, **by_name}
        report.by_id[season] = len(by_id)
        report.by_name[season] = len(by_name)
        report.ambiguous[season] = n_amb
        report.unmatched[season] = len(rows) - len(link)

        # Blank every FM column for this season, then fill only what was matched.
        out.loc[rows, list(SEASON_COLS)] = np.nan
        out.loc[rows, "fm_age"] = np.nan
        out.loc[rows, "contract_until"] = None
        if link:
            idx = pd.Index(list(link.keys()))
            fid = pd.Series(list(link.values()), index=idx)
            lookup = sf.set_index("fmi_player_id")
            out.loc[idx, "fm_age"] = fid.map(lookup["age"]).astype(float)
            for c in (*SEASON_COLS, "potential_is_dynamic", "ca_source", "pa_source"):
                vals = fid.map(lookup[c])
                if c in ("ca_source", "pa_source", "contract_until"):
                    out.loc[idx, c] = vals.astype(object)
                else:
                    out.loc[idx, c] = vals.astype(float)
            out.loc[list(by_id), "fm_match"] = "id"
            out.loc[list(by_name), "fm_match"] = "name"
            out.loc[idx, "fmi_player_id"] = fid.values

    out = out.drop(columns="_row_id")
    return out, report
