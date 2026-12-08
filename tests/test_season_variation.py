"""Guard against the FM26-for-every-season regression, on the shipped feature matrix.

A player's wage and FM ratings must differ between seasons. If they are identical, the same
label/feature row is repeated in train and test and the holdout metric is inflated.
"""

from __future__ import annotations

import pandas as pd
import pytest

from value_wage.config import get_settings


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    path = get_settings().paths.processed_features
    if not path.exists():
        pytest.skip("processed features.parquet not built")
    return pd.read_parquet(path)


def _constant_share(df: pd.DataFrame, col: str) -> float:
    g = df.dropna(subset=[col]).groupby(["player_id", "season"])[col].first().reset_index()
    per = g.groupby("player_id").agg(n_seasons=("season", "nunique"), n_values=(col, "nunique"))
    multi = per[per["n_seasons"] > 1]
    assert len(multi) > 100, "too few multi-season players to test"
    return float((multi["n_values"] == 1).mean())


def test_wage_varies_across_seasons(features: pd.DataFrame) -> None:
    assert _constant_share(features, "wage_pw") < 0.05


def test_current_ability_varies_across_seasons(features: pd.DataFrame) -> None:
    assert _constant_share(features, "current_ability") < 0.50
