"""Optional overlay of externally sourced contract expiry dates and wages.

Contract renewals happen mid-season, and neither FM (one database snapshot per season) nor the
Transfermarkt dump (current contract only) records the contract in force on 1 Aug and 31 May of
each past season. If you obtain such data (e.g. a licensed Capology export), drop it at
`data/raw/external/contracts_wages.csv` and it overrides the FM values per snapshot.

CSV schema (one row per player, season, snapshot):
    player_tm_id   int     Transfermarkt player id (matches `player_tm_id` in the master)
    season         str     "2023-24" | "2024-25" | "2025-26"
    snapshot       str     "start" (1 Aug) | "end" (31 May)
    contract_until str     ISO date (YYYY-MM-DD), optional per row
    wage_pw        float   weekly wage, same currency/unit as FM `wage_pw`, optional per row

Absent file => no-op. A present but malformed file raises; nothing is silently skipped.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED = ("player_tm_id", "season", "snapshot")
VALUE_COLS = ("contract_until", "wage_pw")
VALID_SNAPSHOTS = frozenset({"start", "end"})


def load_external(csv_path: Path) -> pd.DataFrame:
    ext = pd.read_csv(csv_path, dtype={"season": str, "snapshot": str, "contract_until": str})
    missing = [c for c in REQUIRED if c not in ext.columns]
    if missing:
        raise ValueError(f"{csv_path}: missing required columns {missing}")
    if not any(c in ext.columns for c in VALUE_COLS):
        raise ValueError(f"{csv_path}: needs at least one of {list(VALUE_COLS)}")
    bad = set(ext["snapshot"].dropna()) - VALID_SNAPSHOTS
    if bad:
        raise ValueError(f"{csv_path}: snapshot must be start|end, got {sorted(bad)}")
    ext["player_tm_id"] = pd.to_numeric(ext["player_tm_id"], errors="raise").astype("int64")
    if ext.duplicated(list(REQUIRED)).any():
        raise ValueError(f"{csv_path}: duplicate (player_tm_id, season, snapshot) rows")
    if "contract_until" in ext.columns:
        parsed = pd.to_datetime(ext["contract_until"], errors="coerce", format="%Y-%m-%d")
        if (parsed.isna() & ext["contract_until"].notna()).any():
            raise ValueError(f"{csv_path}: contract_until must be YYYY-MM-DD")
    return ext


def apply_external_contracts(frame: pd.DataFrame, csv_path: Path) -> tuple[pd.DataFrame, int]:
    """Override contract_until / wage_pw per (player_tm_id, season, snapshot).

    Returns (frame_with_contract_source, number_of_rows_overridden).
    """
    out = frame.copy()
    out["contract_source"] = "fm"
    if not csv_path.exists():
        return out, 0
    ext = load_external(csv_path)
    key = pd.to_numeric(out["player_tm_id"], errors="coerce")
    out["_k"] = [
        (int(a) if pd.notna(a) else None, b, c)
        for a, b, c in zip(key, out["season"], out["snapshot"], strict=True)
    ]
    for col in (c for c in VALUE_COLS if c in ext.columns):
        sub = ext.dropna(subset=[col])
        lookup = {
            (int(tid), season, snap): val
            for tid, season, snap, val in zip(
                sub["player_tm_id"].tolist(),
                sub["season"].tolist(),
                sub["snapshot"].tolist(),
                sub[col].tolist(),
                strict=True,
            )
        }
        hit = pd.Series([k in lookup for k in out["_k"]], index=out.index)
        out.loc[hit, col] = out.loc[hit, "_k"].map(lookup)
        out.loc[hit, "contract_source"] = "external"
    n_over = int((out["contract_source"] == "external").sum())
    return out.drop(columns="_k"), n_over
