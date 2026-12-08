"""Optional external contract/wage overlay."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from value_wage.sources.external_contracts import apply_external_contracts


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_tm_id": [10, 10, 11],
            "season": ["2023-24", "2023-24", "2023-24"],
            "snapshot": ["start", "end", "start"],
            "contract_until": ["2026-06-30", "2026-06-30", "2025-06-30"],
            "wage_pw": [1000.0, 1000.0, 500.0],
        }
    )


def test_absent_file_is_a_noop(tmp_path: Path) -> None:
    out, n = apply_external_contracts(_frame(), tmp_path / "missing.csv")
    assert n == 0 and (out["contract_source"] == "fm").all()
    assert out["contract_until"].tolist() == _frame()["contract_until"].tolist()


def test_mid_season_renewal_overrides_only_that_snapshot(tmp_path: Path) -> None:
    csv = tmp_path / "ext.csv"
    csv.write_text(
        "player_tm_id,season,snapshot,contract_until,wage_pw\n10,2023-24,end,2028-06-30,2500\n",
        encoding="utf-8",
    )
    out, n = apply_external_contracts(_frame(), csv)
    assert n == 1
    assert out.loc[0, "contract_until"] == "2026-06-30" and out.loc[0, "wage_pw"] == 1000.0
    assert out.loc[1, "contract_until"] == "2028-06-30" and float(out.loc[1, "wage_pw"]) == 2500.0
    assert out.loc[1, "contract_source"] == "external" and out.loc[0, "contract_source"] == "fm"


@pytest.mark.parametrize(
    "body",
    [
        "player_tm_id,season,contract_until\n10,2023-24,2028-06-30\n",  # no snapshot column
        "player_tm_id,season,snapshot,contract_until\n10,2023-24,mid,2028-06-30\n",  # bad snapshot
        "player_tm_id,season,snapshot,contract_until\n10,2023-24,end,30/06/2028\n",  # bad date
        "player_tm_id,season,snapshot,wage_pw\n10,2023-24,end,1\n10,2023-24,end,2\n",  # duplicate
    ],
)
def test_malformed_file_raises(tmp_path: Path, body: str) -> None:
    csv = tmp_path / "ext.csv"
    csv.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        apply_external_contracts(_frame(), csv)
