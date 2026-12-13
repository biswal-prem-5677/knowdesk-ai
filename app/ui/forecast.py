"""Forecast lab: backtested forecasts with honest ranges, plus restock suggestions."""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from insightflow import fmt, viz
from insightflow.forecast import MODEL_LABELS, UNIT
from insightflow.metrics import METRICS

from . import common as C


def render() -> None:
    C.page_header("What might happen next", "Forecast lab", "Every forecast is tested on past data it could not see, compared with a simple baseline, and shown with a range, never a single number.")
    if not C.need_data("forecast"):
        return
    S = C.state()
    ctx, eng = S.ctx, S.ctx.engine
    c1, c2, c3 = st.columns(3)
    avail = [k for k in ["revenue", "orders", "units", "profit"] if k in eng.available_metrics()]
    metric = c1.selectbox("What to forecast", avail, format_func=lambda k: METRICS[k].label, key="fc_metric")
    horizon = c2.select_slider("How far ahead (days)", [7, 14, 30, 60, 90], value=30, key="fc_h")
    prods = ["All products"] + [str(p) for p in ctx.known_values("product")[:80]] if eng.has("product") else ["All products"]
    scope = c3.selectbox("Scope", prods, key="fc_scope", help="A single product is forecast weekly, because daily sales of one product are too noisy.")
    filt = None if scope == "All products" else {"product": [scope]}
    freq = "D" if filt is None else "W"
    h = horizon if freq == "D" else max(2, math.ceil(horizon / 7))
    with st.spinner("Backtesting models on past data…"):
        fc = ctx.forecast(metric, freq, h, filt)
    if not fc.can_forecast:
        C.callout("warn", fc.summary())
        return
    t, kind = fc.total, "money" if METRICS[metric].kind == "money" else "int"
    f = (lambda v: fmt.money(v)) if kind == "money" else (lambda v: fmt.number(v))
    row = fc.leaderboard[fc.leaderboard["model"] == fc.model].iloc[0]
    m = st.columns([1, 1.5, 1, 1])
    m[0].metric(f"Expected, next {h} {UNIT[freq]}s", f(t["expected"]), fmt.pct(t["change_pct"], 1, True) if t["change_pct"] is not None else None, help="Total over the horizon versus the same number of most recent periods.")
    m[1].metric("80% range", f"{f(t['lo80'])} – {f(t['hi80'])}", help="About 8 in 10 comparable past forecasts landed inside a range built the same way.")
    m[2].metric("Typical error (backtest)", fmt.pct(row["wape"]), help="Weighted absolute percentage error on past windows the model could not see.")
    m[3].metric("vs simple baseline", f"{fc.skill:+.0f}%" if fc.model != fc.baseline else "no better", help=f"Baseline: {MODEL_LABELS[fc.baseline]}. Positive means the chosen method made smaller errors.")
    C.show_fig(viz.forecast(fc.history, fc.table, f"{METRICS[metric].label}: recent actuals and forecast ({scope})", kind, tail=90 if freq == "D" else 30), key="fc_chart")
    st.caption(fc.summary())
    for w in fc.warnings:
        C.callout("warn", w)
    with st.expander("How good is this method? (backtest on unseen data)"):
        lb = fc.leaderboard.copy()
        lb["model"] = lb["model"].map(lambda k: MODEL_LABELS.get(k, k)) + lb["model"].map(lambda k: "  ← chosen" if k == fc.model else ("  (baseline)" if k == fc.baseline else ""))
        C.show_df(C.pretty(lb[["model", "wape", "mase", "bias", "vs_baseline_pct"]], pct=["wape", "bias"], decimals=["mase", "vs_baseline_pct"],
                           rename={"model": "Method", "wape": "Typical error (WAPE)", "mase": "MASE (<1 beats naive)", "bias": "Bias", "vs_baseline_pct": "Better than baseline %"}))
        st.caption(f"Tested on {fc.n_folds} rolling windows; ranges calibrated on {fc.calib_folds} past forecasts, of which {fc.coverage80:.0f}% landed inside the 80% range (a well-calibrated range is close to 80%).")
        lf = fc.last_fold
        if len(lf):
            C.show_fig(viz.line(lf.melt("date", var_name="series", value_name="value").pivot(index="date", columns="series", values="value").reset_index().rename(columns={"actual": "value"})[["date", "value"]],
                                "date", "value", "Last backtest window: actual (what really happened)", kind), key="fc_lastfold")
    with st.expander("Forecastability and assumptions"):
        fa = fc.forecastability
        st.markdown(f"- Demand pattern: **{fa.pattern}** (average gap between sales {fa.adi:.2f} periods; variability {fa.cv2:.2f}); {fa.zero_share:.0%} of periods have no sales.")
        st.markdown(f"- Repeating seasonal pattern strength: **{fa.seasonal_strength:.0%}** (cycle length {fa.season_length}).")
        for a in fc.assumptions:
            st.markdown(f"- {a}")
    st.download_button("Download forecast (CSV)", fc.table.to_csv(index=False).encode(), "forecast.csv", "text/csv", key="dl_fc")
    if S.stock is not None and eng.has("product"):
        st.subheader("Restock suggestions")
        with st.spinner("Forecasting demand per product…"):
            rs = ctx.restock()
        if rs is None or rs.empty:
            st.caption("Not enough product history to suggest reorders.")
        else:
            now = int((rs["status"] == "Reorder now").sum())
            C.callout("bad" if now else "good", f"{now} product{'s' if now != 1 else ''} should be reordered now." if now else "Nothing needs reordering right now.")
            d = rs.copy()
            d["stock_runs_out"] = pd.to_datetime(d["stock_runs_out"]).dt.strftime("%d %b %Y")
            C.show_df(C.pretty(d, integer=["stock_on_hand", "lead_time_days", "suggested_order_qty"], decimals=["forecast_per_day", "days_of_cover"],
                               rename={"stock_on_hand": "In stock", "lead_time_days": "Lead time (days)", "forecast_per_day": "Forecast / day", "days_of_cover": "Days of cover", "stock_runs_out": "Runs out about", "suggested_order_qty": "Order quantity", "status": "Status"}))
            st.caption("Order quantity covers lead time plus a 7-day review period, with a safety buffer for a 95% service level, based on each product's forecast and its typical forecast error.")
