"""AnalysisContext: one place that owns the engine and caches every expensive analysis.

Pages, chat tools and reports all go through here, so they always agree and nothing is computed twice.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import segments
from .anomalies import detect_series_anomalies, detect_stockouts
from .cleaning import CleaningSession
from .drivers import DriverReport, explain_change
from .engine import Engine
from .forecast import ForecastResult, forecast_series
from .inventory import restock_plan
from .metrics import METRICS
from .periods import Period, last_complete
from .profile import DatasetProfile, profile_dataset
from .profitability import quadrant
from .series import to_series


@dataclass
class AnalysisContext:
    engine: Engine
    session: CleaningSession | None = None
    business_name: str = "Your business"
    stock: pd.DataFrame | None = None
    cache: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- basics
    @property
    def version(self) -> str:
        return self.cached("version", lambda: hashlib.sha1(
            pd.util.hash_pandas_object(self.engine.df, index=False).to_numpy().tobytes()).hexdigest()[:12])

    def cached(self, key, fn):
        if key not in self.cache:
            self.cache[key] = fn()
        return self.cache[key]

    def last_month(self) -> Period:
        return last_complete("month", self.engine.as_of)

    # ---------------------------------------------------------------- analyses
    def series(self, metric="revenue", freq="D", filters=None):
        fk = tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in (filters or {}).items()))
        return self.cached(("series", metric, freq, fk), lambda: to_series(self.engine, metric, freq, filters))

    def anomalies(self, z: float = 4.0) -> pd.DataFrame:
        return self.cached(("anom", z), lambda: detect_series_anomalies(self.series("revenue", "D")[0], "D", z_thresh=z))

    def stockouts(self) -> pd.DataFrame:
        return self.cached("stockouts", lambda: detect_stockouts(self.engine))

    def drivers(self, metric: str, cur: Period, base: Period) -> DriverReport:
        return self.cached(("drv", metric, cur.start, cur.end, base.start, base.end),
                           lambda: explain_change(self.engine, metric, cur, base))

    def forecast(self, metric="revenue", freq="D", horizon=30, filters=None) -> ForecastResult:
        fk = tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in (filters or {}).items()))

        def build():
            y, notes = self.series(metric, freq, filters)
            kind = "money" if METRICS[metric].kind == "money" else "int"
            res = forecast_series(y, freq, horizon, kind=kind)
            res.warnings = notes + res.warnings
            so = self.stockouts()
            if res.can_forecast and not so.empty and metric in ("revenue", "units", "profit"):
                recent = so[so["end"] >= pd.Timestamp(self.engine.as_of) - pd.Timedelta(days=35)]
                if filters:
                    recent = recent[recent["product"].isin((filters or {}).get("product", []))]
                if not recent.empty:
                    r = recent.iloc[0]
                    res.warnings.append(
                        f"{r['product']} had no sales for {int(r['days'])} days ({r['start']:%d %b}–{r['end']:%d %b}) inside the most recent weeks. "
                        "That may pull the starting level down; the forecast assumes recent behaviour continues.")
            return res
        return self.cached(("fc", metric, freq, horizon, fk), build)

    def rfm(self):
        return self.cached("rfm", lambda: segments.rfm(self.engine))

    def winback(self) -> pd.DataFrame:
        return self.cached("winback", lambda: segments.winback_list(self.engine))

    def concentration(self):
        return self.cached("conc", lambda: segments.concentration(self.engine))

    def quadrant(self, dim="product", period: Period | None = None) -> dict:
        key = ("quad", dim, period.start if period else None, period.end if period else None)
        return self.cached(key, lambda: quadrant(self.engine, dim, period))

    def profile(self, stage: str = "current") -> DatasetProfile | None:
        if self.session is None:
            return None
        n_applied = len(self.session.applied)
        return self.cached(("profile", stage, n_applied if stage == "current" else 0), lambda: profile_dataset(self.session, stage))

    def pending_flags(self) -> dict | None:
        """Suspicious rows that were flagged but are still included in every number."""
        if self.session is None or "_flag_outlier" not in self.session.working.columns:
            return None
        w = self.session.working
        m = w["_flag_outlier"].fillna(False).astype(bool)
        return {"rows": int(m.sum()), "revenue": float(w.loc[m, "revenue"].sum())} if m.any() else None

    def known_values(self, dim: str) -> list[str]:
        return self.cached(("vals", dim), lambda: self.engine.distinct(dim, 300))

    # ---------------------------------------------------------------- restock
    def restock(self, top: int = 24) -> pd.DataFrame | None:
        if self.stock is None or self.stock.empty or not self.engine.has("product"):
            return None

        def build():
            demand = {}
            prods = [p for p in self.stock["product"].tolist()][:top]
            for p in prods:
                y, _ = self.series("units", "W", {"product": [p]})
                if len(y) < 8:
                    continue
                fc = self.forecast("units", "W", 4, {"product": [p]})
                if fc.can_forecast and fc.sigma is not None:
                    demand[p] = {"mu_week": float(fc.table["yhat"].mean()), "sigma_week": float(np.mean(fc.sigma))}
                else:
                    demand[p] = {"mu_week": float(y.tail(4).mean()), "sigma_week": float(y.tail(8).std() or 0.0)}
            return restock_plan(self.stock, demand, self.engine.as_of)
        return self.cached(("restock", len(self.stock)), build)
