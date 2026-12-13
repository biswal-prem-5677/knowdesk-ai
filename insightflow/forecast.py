"""Forecasting you can defend.

Every forecast is backtested on past data it could not see (rolling origin), compared with a naive baseline,
given prediction intervals calibrated on its own past errors, and refused when there is not enough history.
A model is only chosen over the baseline if it is meaningfully better; otherwise the baseline is used and says so.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .fmt import money, number, pct

MIN_OBS = {"D": 56, "W": 26, "M": 18}
SEASON = {"D": 7, "W": 52, "M": 12}
MA_WINDOW = {"D": 28, "W": 4, "M": 3}
MAX_FIT = {"D": 420, "W": 156, "M": 60}
PANDAS_FREQ = {"D": "D", "W": "7D", "M": "MS"}
UNIT = {"D": "day", "W": "week", "M": "month"}
Z = {80: 1.2816, 95: 1.9600}
MODEL_LABELS = {
    "naive": "Repeat the last value", "seasonal_naive": "Repeat the last cycle (e.g. last week)",
    "seasonal_avg": "Typical weekly pattern (median of recent cycles)", "moving_avg": "Recent average",
    "ses": "Exponential smoothing", "holt_winters": "Holt-Winters (trend + seasonality)",
    "tsb": "Intermittent-demand model (TSB)", "combo": "Blend: typical pattern + Holt-Winters",
}


def season_length(freq: str, n: int) -> int:
    m = SEASON[freq]
    return m if n >= 2 * m else 1


# ----------------------------------------------------------------------------- models
def f_naive(y, h, m, w):
    return np.full(h, y[-1])


def f_snaive(y, h, m, w):
    if m <= 1 or len(y) < m:
        return f_naive(y, h, m, w)
    return y[-m:][np.arange(h) % m]


def f_ma(y, h, m, w):
    return np.full(h, y[-min(len(y), w):].mean())


def f_savg(y, h, m, w, k=4):
    if m <= 1 or len(y) < 2 * m:
        return f_ma(y, h, m, w)
    cyc = min(k, len(y) // m)
    arr = y[len(y) - cyc * m:].reshape(cyc, m)
    prof = np.median(arr, axis=0) if cyc >= 3 else arr.mean(axis=0)
    return prof[np.arange(h) % m]


def f_ses(y, h, m, w):
    best, best_sse = y[-1], np.inf
    for a in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
        lvl, sse = y[0], 0.0
        for t in range(1, len(y)):
            sse += (y[t] - lvl) ** 2
            lvl = lvl + a * (y[t] - lvl)
        if sse < best_sse:
            best, best_sse = lvl, sse
    return np.full(h, best)


def f_hw(y, h, m, w):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    yy = np.asarray(y[-MAX_FIT.get({7: "D", 52: "W", 12: "M"}.get(m, "D"), 420):], float)
    seasonal = "add" if m > 1 and len(yy) >= 2 * m else None
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            kw = dict(trend="add", damped_trend=True, initialization_method="estimated")
            if seasonal:
                kw.update(seasonal="add", seasonal_periods=m)
            fc = ExponentialSmoothing(yy, **kw).fit(optimized=True).forecast(h)
        fc = np.asarray(fc, float)
        if not np.all(np.isfinite(fc)):
            raise ValueError("non-finite")
        return fc
    except Exception:  # noqa: BLE001 - robust fallback, never crash a dashboard
        return f_savg(y, h, m, w)


def f_tsb(y, h, m, w, alpha=0.1, beta=0.1):
    y = np.asarray(y, float)
    nz = y > 0
    if not nz.any():
        return np.zeros(h)
    p, z = float(nz[: min(len(y), 12)].mean()) or float(nz.mean()), float(y[nz][:3].mean())
    for t in range(len(y)):
        p += alpha * ((1.0 if nz[t] else 0.0) - p)
        if nz[t]:
            z += beta * (y[t] - z)
    return np.full(h, p * z)


ALL_MODELS = {"naive": f_naive, "seasonal_naive": f_snaive, "seasonal_avg": f_savg, "moving_avg": f_ma, "ses": f_ses,
              "holt_winters": f_hw, "tsb": f_tsb}


def _safe(f, tr, h, m, w):
    try:
        out = np.asarray(f(tr, h, m, w), float)
        return out if out.shape == (h,) and np.all(np.isfinite(out)) else f_naive(tr, h, m, w)
    except Exception:  # noqa: BLE001
        return f_naive(tr, h, m, w)


def _predict(name, tr, h, m, w):
    if name == "combo":
        return 0.5 * (_safe(f_savg, tr, h, m, w) + _safe(f_hw, tr, h, m, w))
    return _safe(ALL_MODELS[name], tr, h, m, w)


# ----------------------------------------------------------------------------- diagnostics
@dataclass
class Forecastability:
    n: int
    zero_share: float
    adi: float
    cv2: float
    pattern: str
    seasonal_strength: float
    season_length: int
    can_forecast: bool
    reasons: list[str]


def assess(y: pd.Series, freq: str) -> Forecastability:
    v = y.to_numpy(float)
    n = len(v)
    nz = v[v > 0]
    zero_share = float((v == 0).mean()) if n else 1.0
    adi = n / len(nz) if len(nz) else float("inf")
    cv2 = float((nz.std() / nz.mean()) ** 2) if len(nz) > 1 and nz.mean() > 0 else 0.0
    pattern = ("lumpy" if adi >= 1.32 and cv2 >= 0.49 else "intermittent" if adi >= 1.32
               else "erratic" if cv2 >= 0.49 else "smooth")
    m = season_length(freq, n)
    strength = 0.0
    if m > 1 and n >= 2 * m and np.var(v) > 0:
        prof = pd.Series(v).groupby(np.arange(n) % m).transform("mean").to_numpy()
        strength = float(max(0.0, 1 - np.var(v - prof) / np.var(v)))
    reasons = []
    if n < MIN_OBS[freq]:
        reasons.append(f"Only {n} {UNIT[freq]}s of history; at least {MIN_OBS[freq]} are needed for a backtest you can trust.")
    if v.sum() <= 0:
        reasons.append("There are no sales in this series.")
    return Forecastability(n, zero_share, adi, cv2, pattern, strength, m, not reasons, reasons)


def _metrics(actual, fc, train, m):
    e = actual - fc
    mae = float(np.mean(np.abs(e)))
    d = np.abs(train[m:] - train[:-m]) if m > 1 and len(train) > m else np.abs(np.diff(train))
    scale = float(d.mean()) if len(d) else 0.0
    tot = float(np.abs(actual).sum())
    return {"mae": mae, "rmse": float(np.sqrt(np.mean(e ** 2))), "wape": float(np.abs(e).sum() / tot * 100) if tot > 0 else np.nan,
            "mase": mae / scale if scale > 0 else np.nan, "bias": float(e.sum() / tot * 100) if tot > 0 else np.nan}


def _cutoffs(n, h, min_train, k, step):
    return sorted(c for c in (n - h - i * step for i in range(k)) if c >= min_train)


# ----------------------------------------------------------------------------- result
@dataclass
class ForecastResult:
    freq: str
    horizon: int
    kind: str
    history: pd.Series
    can_forecast: bool
    forecastability: Forecastability
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    model: str = ""
    baseline: str = ""
    leaderboard: pd.DataFrame = field(default_factory=pd.DataFrame)
    last_fold: pd.DataFrame = field(default_factory=pd.DataFrame)
    n_folds: int = 0
    calib_folds: int = 0
    coverage80: float | None = None
    total: dict = field(default_factory=dict)
    skill: float | None = None
    warnings: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    sigma: np.ndarray | None = None

    def _fmt(self, x) -> str:
        return money(x) if self.kind == "money" else number(x)

    def summary(self) -> str:
        if not self.can_forecast:
            return "No forecast: " + " ".join(self.forecastability.reasons)
        t, u = self.total, UNIT[self.freq]
        s = (f"Expected total over the next {self.horizon} {u}s: {self._fmt(t['expected'])} "
             f"(80% range {self._fmt(t['lo80'])} to {self._fmt(t['hi80'])})")
        if t.get("change_pct") is not None:
            s += f", {pct(t['change_pct'], 1, True)} versus the previous {self.horizon} {u}s ({self._fmt(t['previous'])})"
        s += f". Method: {MODEL_LABELS.get(self.model, self.model)}."
        row = self.leaderboard[self.leaderboard["model"] == self.model]
        if len(row):
            wape = row["wape"].iloc[0]
            s += f" In backtests on unseen data its typical error was {pct(wape)} (WAPE)"
            if self.skill is not None and self.model != self.baseline:
                s += f", {abs(self.skill):.0f}% {'better' if self.skill >= 0 else 'worse'} than the simple baseline"
            elif self.model == self.baseline:
                s += ", and no model beat this simple baseline by a meaningful margin"
            s += "."
        return s


def forecast_series(y: pd.Series, freq: str = "D", horizon: int = 30, n_folds: int = 5, kind: str = "money",
                    nonneg: bool | None = None) -> ForecastResult:
    y = y.astype(float)
    fa = assess(y, freq)
    res = ForecastResult(freq, horizon, kind, y, fa.can_forecast, fa)
    if not fa.can_forecast:
        return res
    v, n, h = y.to_numpy(), len(y), horizon
    min_train = MIN_OBS[freq]
    cuts = _cutoffs(n, h, min_train, n_folds, h)
    if len(cuts) < 2:
        cuts = _cutoffs(n, h, min_train, n_folds, max(1, h // 2))
    if not cuts:
        res.can_forecast = False
        fa.reasons.append(f"A {h}-{UNIT[freq]} forecast needs more history than the {n} {UNIT[freq]}s available.")
        res.forecastability = fa
        return res
    nonneg = bool((v >= 0).mean() > 0.99) if nonneg is None else nonneg
    w = MA_WINDOW[freq]
    names = ["naive", "moving_avg", "ses"] + (["seasonal_naive"] if season_length(freq, n) > 1 else [])
    if fa.pattern in ("intermittent", "lumpy"):
        names += ["tsb"]
    else:
        names += (["seasonal_avg"] if season_length(freq, n) > 1 else []) + ["holt_winters"]
        if season_length(freq, n) > 1:
            names += ["combo"]
    fcs: dict[str, list] = {k: [] for k in names}
    actuals, trains = [], []
    for c in cuts:
        tr, m = v[:c], season_length(freq, c)
        actuals.append(v[c:c + h])
        trains.append((tr, m))
        for k in names:
            fcs[k].append(_predict(k, tr, h, m, w))
    rows = []
    for k, lst in fcs.items():
        ms = [_metrics(a, f, tr, m) for a, f, (tr, m) in zip(actuals, lst, trains)]
        rows.append({"model": k, **{q: float(np.nanmean([x[q] for x in ms])) if not all(np.isnan([x[q] for x in ms])) else np.nan
                                    for q in ("mase", "wape", "mae", "rmse", "bias")}})
    board = pd.DataFrame(rows)
    board["_key"] = board["mase"].where(board["mase"].notna(), board["wape"])
    board = board.sort_values(["_key", "model"]).reset_index(drop=True)
    baseline = "seasonal_naive" if season_length(freq, n) > 1 else "naive"
    bkey = float(board.loc[board["model"] == baseline, "_key"].iloc[0])
    board["vs_baseline_pct"] = (1 - board["_key"] / bkey) * 100 if bkey > 0 else np.nan
    best = board.iloc[0]
    chosen = best["model"]
    if chosen != baseline and (pd.isna(best["vs_baseline_pct"]) or best["vs_baseline_pct"] < 3):
        chosen = baseline
        res.warnings.append("No model beat the simple baseline by a meaningful margin on past data, so the baseline is used. "
                            "Treat the forecast as a rough guide.")
    res.model, res.baseline, res.n_folds = chosen, baseline, len(cuts)
    res.leaderboard = board.drop(columns="_key")
    res.skill = float(board.loc[board["model"] == chosen, "vs_baseline_pct"].iloc[0])
    if len(cuts) < 3:
        res.warnings.append(f"Only {len(cuts)} backtest fold(s) fit in the history, so the accuracy estimate is uncertain.")

    # interval calibration on a denser set of past forecasts of the chosen model
    cal = _cutoffs(n, h, min_train, 12, max(1, h // 2))
    E = np.array([actuals_i - _predict(chosen, v[:c], h, season_length(freq, c), w)
                  for c in cal for actuals_i in [v[c:c + h]]]) if cal else np.empty((0, h))
    if len(E) < 2:
        E = np.array([a - f for a, f in zip(actuals, fcs[chosen])])
        res.warnings.append("Prediction intervals are based on very few past forecasts and may be too narrow.")
    res.calib_folds = len(E)
    win = max(1, h // 7)
    sig = np.sqrt(np.mean(E ** 2, axis=0))
    sig = np.maximum.accumulate(pd.Series(sig).rolling(win, center=True, min_periods=1).mean().to_numpy())
    res.coverage80 = float(np.mean(np.abs(E) <= Z[80] * sig)) * 100
    res.sigma = sig
    fc = _predict(chosen, v, h, season_length(freq, n), w)
    if nonneg:
        fc = np.clip(fc, 0, None)
    idx = pd.date_range(y.index[-1] + pd.tseries.frequencies.to_offset(PANDAS_FREQ[freq]), periods=h, freq=PANDAS_FREQ[freq])
    tbl = pd.DataFrame({"date": idx, "yhat": fc})
    for lv, z in Z.items():
        tbl[f"lo{lv}"] = fc - z * sig
        tbl[f"hi{lv}"] = fc + z * sig
        if nonneg:
            tbl[f"lo{lv}"] = tbl[f"lo{lv}"].clip(lower=0)
    res.table = tbl
    T = E.sum(axis=1)
    sig_tot = max(float(np.sqrt(np.mean(T ** 2))), float(np.sqrt(np.sum(sig ** 2))))
    if len(E) < 4:
        sig_tot *= 1.5
    tot = float(fc.sum())
    prev = float(v[-h:].sum())
    res.total = {"expected": tot, "previous": prev, "change_pct": (tot - prev) / prev * 100 if prev > 0 else None}
    for lv, z in Z.items():
        res.total[f"lo{lv}"] = max(0.0, tot - z * sig_tot) if nonneg else tot - z * sig_tot
        res.total[f"hi{lv}"] = tot + z * sig_tot
    last_c = cuts[-1]
    res.last_fold = pd.DataFrame({"date": y.index[last_c:last_c + h], "actual": actuals[-1], "forecast": fcs[chosen][-1] if chosen in fcs else _predict(chosen, v[:last_c], h, season_length(freq, last_c), w)})
    if fa.pattern in ("intermittent", "lumpy"):
        res.warnings.append(f"Demand is {fa.pattern} ({fa.zero_share:.0%} of {UNIT[freq]}s have no sales), so day-level accuracy is limited; "
                            "rely on the totals rather than individual periods.")
    elif fa.zero_share > 0.2:
        res.warnings.append(f"{fa.zero_share:.0%} of {UNIT[freq]}s have no sales, which makes the forecast less precise.")
    if h > n / 3:
        res.warnings.append("The horizon is long relative to the history, so the range is wide and less reliable.")
    if freq == "D" and n < 730:
        res.warnings.append("With under two years of history, yearly patterns (festivals, seasons) cannot be learned and are not in the forecast.")
    res.assumptions = [
        f"The recent {'weekly ' if season_length(freq, n) == 7 else ''}pattern and level continue.",
        "Promotions, price changes, holidays, stock-outs and ad spend are not modelled.",
        "Ranges come from this series' own past forecast errors: they assume the future is about as predictable as the recent past.",
    ]
    return res
