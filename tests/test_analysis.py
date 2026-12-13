import numpy as np
import pandas as pd
import pytest

from insightflow.drivers import explain_change, price_volume_mix
from insightflow.forecast import forecast_series
from insightflow.inventory import restock_plan
from insightflow.periods import month_period
from insightflow.recommend import build_recommendations
from insightflow.scenarios import run_scenario


def test_driver_analysis_finds_planted_causes(ctx, bundle):
    rep = explain_change(ctx.engine, "revenue", month_period(2026, 10), month_period(2026, 9))
    assert rep.delta < 0 and rep.contributions["product"].iloc[0]["product"] == bundle.truth["stockout_product"]
    assert rep.contributions["product"].iloc[0]["share_of_change"] > 50
    assert rep.discount_by.iloc[0, 0] == "East" and rep.discount_by.iloc[0]["change_pp"] > 10
    assert bundle.truth["stockout_product"] in rep.stockouts["product"].tolist()


def test_price_volume_mix_adds_up_exactly(ctx):
    cur, base = month_period(2026, 10), month_period(2026, 9)
    t, _ = price_volume_mix(ctx.engine, cur, base)
    k = ctx.engine.kpis(cur, ["revenue"])["revenue"] - ctx.engine.kpis(base, ["revenue"])["revenue"]
    assert t["total"] == pytest.approx(k, abs=1e-6)
    _, by_region = price_volume_mix(ctx.engine, cur, base, by="region")
    assert by_region["total"].sum() == pytest.approx(k, abs=1e-6) and by_region.iloc[0]["region"] == "East"   # most negative price effect


def test_detectors_find_exactly_the_planted_events(ctx, bundle):
    so = ctx.stockouts()
    assert so["product"].tolist() == [bundle.truth["stockout_product"]]           # no false alarms on 23 other products
    r = so.iloc[0]
    assert r["start"] == pd.Timestamp("2026-10-09") and r["end"] == pd.Timestamp("2026-10-23")
    an = ctx.anomalies()
    assert set(an["date"].dt.strftime("%Y-%m-%d")) == {bundle.truth["outage_date"], bundle.truth["spike_date"]}


def test_recommendations_are_evidence_backed(ctx):
    recs = {r.id: r for r in build_recommendations(ctx)}
    assert recs["driver"].confidence == "High" and any("consecutive days" in e for e in recs["driver"].evidence)
    assert "East" in " ".join(recs["margin"].evidence) and "stockouts" in recs and "thin_margin" in recs
    assert all(r.caution for r in recs.values())


def test_segments_cover_every_customer(ctx):
    t, g = ctx.rfm()
    assert g["customers"].sum() == len(t) and g["share_of_revenue"].sum() == pytest.approx(100)


def _series(n=400, seed=1, noise=6.0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.Series(100 + 0.1 * np.arange(n) + np.tile([0, -5, -3, 2, 10, 25, 18], n // 7 + 1)[:n] + rng.normal(0, noise, n), index=idx)


def test_forecast_beats_baseline_and_ranges_are_calibrated():
    r = forecast_series(_series(), "D", 30)
    assert r.can_forecast and r.skill > 10 and 65 <= r.coverage80 <= 97
    assert (r.table["lo80"] <= r.table["yhat"]).all() and (r.table["yhat"] <= r.table["hi80"]).all() and (r.table["lo95"] <= r.table["lo80"]).all()
    assert r.total["lo80"] < r.total["expected"] < r.total["hi80"] and len(r.table) == 30


def test_forecast_refuses_when_data_is_insufficient():
    assert not forecast_series(_series().iloc[:30], "D", 14).can_forecast
    assert not forecast_series(pd.Series(0.0, index=pd.date_range("2025-01-01", periods=100)), "D", 14).can_forecast


def test_forecast_uses_baseline_when_nothing_beats_it():
    rng = np.random.default_rng(3)
    y = pd.Series(rng.normal(100, 20, 200), index=pd.date_range("2025-01-01", periods=200))
    r = forecast_series(y, "D", 14)
    assert r.can_forecast and (r.model == r.baseline or r.skill >= 3)


def test_intermittent_demand_is_detected():
    rng = np.random.default_rng(2)
    y = pd.Series(rng.poisson(0.3, 300).astype(float), index=pd.date_range("2025-01-01", periods=300))
    r = forecast_series(y, "D", 28, kind="int")
    assert r.forecastability.pattern in ("intermittent", "lumpy") and any("intermittent" in w or "lumpy" in w for w in r.warnings)


def test_breakeven_price_maths():
    base = {"revenue": 1000.0, "units": 100.0, "costed_revenue": 1000.0, "cost": 700.0}       # 30% margin
    r = run_scenario(base, price_pct=5, elasticity=0)
    assert r.breakeven_volume_pct == pytest.approx(-5 / 35 * 100)
    r2 = run_scenario(base, price_pct=5, volume_pct=r.breakeven_volume_pct)
    prof = r2.table.set_index("Metric").loc["Gross profit"]
    assert prof["Scenario"] == pytest.approx(prof["Current"])                                 # exactly profit-neutral


def test_restock_flags_products_that_run_out_before_delivery():
    stock = pd.DataFrame({"product": ["A", "B"], "stock_on_hand": [10, 500], "lead_time_days": [14, 7]})
    out = restock_plan(stock, {"A": {"mu_week": 7, "sigma_week": 2}, "B": {"mu_week": 7, "sigma_week": 2}}, pd.Timestamp("2026-10-31"))
    assert out.set_index("product").loc["A", "status"] == "Reorder now" and out.set_index("product").loc["B", "status"] == "OK"
    assert out.set_index("product").loc["A", "suggested_order_qty"] > 0
