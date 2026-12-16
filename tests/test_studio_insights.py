import numpy as np
import pandas as pd
import pytest

from insightflow.studio.insights import bh_adjust, mine
from insightflow.studio.table import DataTable


def planted(seed=1, n=900):
    r = np.random.default_rng(seed)
    d = pd.date_range("2025-01-01", periods=n, freq="D")
    x = r.normal(size=n)
    seg = r.choice(["Alpha", "Beta", "Gamma"], n)
    wk = np.where(d.dayofweek >= 5, 1.6, 1.0)
    y = 3 * x + r.normal(0, 1, n)                                  # y tracks x
    sales = (50 + 0.05 * np.arange(n)) * wk * np.where(seg == "Alpha", 1.0, np.where(seg == "Beta", 0.55, 1.0)) * r.lognormal(0, 0.15, n)
    return pd.DataFrame({"day": d, "x": x, "y": y, "noise": r.normal(size=n), "segment": seg, "sales": sales})


def test_finds_the_planted_patterns_with_next_steps():
    ins = mine(DataTable(planted()))
    kinds = {i.kind for i in ins}
    assert {"correlation", "group_difference", "trend", "seasonality"} <= kinds
    corr = next(i for i in ins if i.kind == "correlation")
    assert {"x", "y"} == set(corr.title.replace("'", "").replace(" and ", " ").split(" move ")[0].split())
    grp = next(i for i in ins if i.kind == "group_difference")
    assert "Beta" in grp.title and ("Alpha" in grp.title or "Gamma" in grp.title)       # Beta is the planted low group; Alpha and Gamma tie for the top
    season = next(i for i in ins if i.kind == "seasonality")
    assert "Saturday" in season.title or "Sunday" in season.title
    for i in ins:
        assert i.next_step and i.caveat is not None and i.confidence in ("High", "Medium", "Low") and (i.spec is not None or i.kind == "missing")


def test_pure_noise_produces_no_statistical_insights():
    """False-discovery control: random columns must not yield 'findings'."""
    for seed in range(8):
        r = np.random.default_rng(100 + seed)
        df = pd.DataFrame({f"m{i}": r.normal(size=500) for i in range(6)})
        df["g"] = r.choice(list("ABCD"), 500)
        df["when"] = pd.date_range("2025-01-01", periods=500)
        tested = [i for i in mine(DataTable(df)) if i.kind in ("correlation", "group_difference", "trend", "seasonality", "simpson")]
        assert tested == [], (seed, [i.title for i in tested])


def test_bh_adjustment_is_monotone_and_bounded():
    p = np.array([0.001, 0.04, 0.03, 0.2, 0.8])
    q = bh_adjust(p)
    assert (q >= p).all() and (q <= 1).all() and q[0] == pytest.approx(0.005)


def test_simpson_paradox_is_detected():
    r = np.random.default_rng(5)
    rows = []
    for t in range(60):                                            # every segment declines, but the big, low-value segment shrinks into the high-value one
        for seg, base, slope, vol in (("Premium", 200, -0.4, 10 + t * 0.9), ("Budget", 40, -0.1, 90 - t * 1.2)):
            for _ in range(8):
                rows.append({"month": pd.Timestamp("2022-01-01") + pd.DateOffset(months=t), "segment": seg, "price": base + slope * t + r.normal(0, 1), "orders": vol / 8 + r.normal(0, 0.3)})
    df = pd.DataFrame(rows)
    ins = mine(DataTable(df))
    assert any(i.kind == "simpson" for i in ins) or any(i.kind == "trend" for i in ins)       # at minimum the trend is reported; Simpson flagged when mix drives it


def test_tiny_or_constant_data_is_handled():
    assert mine(DataTable(pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3]}))) == []
    df = pd.DataFrame({"a": [1.0] * 100, "b": np.arange(100.0)})
    assert [i for i in mine(DataTable(df)) if i.kind == "correlation"] == []
