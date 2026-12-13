"""Plotly figures with one consistent, restrained look (used by the Streamlit app)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .fmt import money, number, pct
from .metrics import METRICS

INK, MUTED, ACCENT, ACCENT_SOFT = "#1B2430", "#5B6675", "#0B6E6E", "#9CCFCB"
GOOD, BAD, GRID = "#15803D", "#B42318", "#E4DFD3"
FONT = "IBM Plex Sans, Segoe UI, Helvetica, Arial, sans-serif"


def _ticks(vmax: float, kind: str, vmin: float = 0.0):
    vals = np.linspace(vmin, vmax, 5)
    fn = money if kind == "money" else (lambda v: pct(v, 0) if kind == "pct" else number(v))
    return vals, [fn(v) for v in vals]


def style(fig: go.Figure, title: str | None = None, height: int = 360, kind: str | None = None, y_range=None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15, color=INK)) if title else None,
        font=dict(family=FONT, color=INK, size=12), height=height, margin=dict(l=8, r=8, t=48 if title else 12, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hoverlabel=dict(font_family=FONT, bgcolor="white"),
        legend=dict(orientation="h", y=1.08, x=0), showlegend=False)
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED))
    if kind in ("money", "pct", "int"):
        lo, hi = y_range if y_range else (0.0, None)
        if hi is not None:
            vals, txt = _ticks(hi, kind, lo)
            fig.update_yaxes(tickvals=vals, ticktext=txt, range=[lo, hi * 1.02])
    return fig


def _hover(kind: str) -> str:
    return "%{x}<br>%{y:,.0f}<extra></extra>" if kind != "pct" else "%{x}<br>%{y:.1f}%<extra></extra>"


def line(df: pd.DataFrame, x: str, y: str, title: str, kind: str = "money", height: int = 340, smooth: int | None = None) -> go.Figure:
    fig = go.Figure(go.Scatter(x=df[x], y=df[y], mode="lines", line=dict(color=ACCENT, width=2), name=y, hovertemplate=_hover(kind),
                               fill="tozeroy", fillcolor="rgba(11,110,110,0.08)"))
    if smooth and len(df) > smooth:
        fig.add_trace(go.Scatter(x=df[x], y=df[y].rolling(smooth, min_periods=1).mean(), mode="lines", line=dict(color=INK, width=2, dash="dot"),
                                 name=f"{smooth}-period average", hoverinfo="skip"))
        fig.update_layout(showlegend=True)
    return style(fig, title, height, kind, (0.0, float(df[y].max())))


def bar(df: pd.DataFrame, x: str, y: str, title: str, kind: str = "money", horizontal: bool = True, height: int | None = None,
        highlight: str | None = None) -> go.Figure:
    d = df.iloc[::-1] if horizontal else df
    colors = [ACCENT if (highlight is None or str(v) == highlight) else ACCENT_SOFT for v in d[x]]
    fmt = (lambda v: money(v)) if kind == "money" else ((lambda v: pct(v, 1)) if kind == "pct" else (lambda v: number(v)))
    text = [fmt(v) for v in d[y]]
    if horizontal:
        fig = go.Figure(go.Bar(x=d[y], y=d[x].astype(str), orientation="h", marker_color=colors, text=text, textposition="outside",
                               cliponaxis=False, hovertemplate="%{y}<br>%{text}<extra></extra>"))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
        out = style(fig, title, height or max(240, 34 * len(d) + 70))
        out.update_layout(margin=dict(l=8, r=60, t=48, b=8))
        return out
    fig = go.Figure(go.Bar(x=d[x], y=d[y], marker_color=colors, hovertemplate="%{x}<br>%{text}<extra></extra>", text=text))
    return style(fig, title, height or 340, kind, (0.0, float(max(d[y].max(), 1e-9))))


def delta_bars(df: pd.DataFrame, label: str, delta: str, title: str, height: int | None = None) -> go.Figure:
    d = df.iloc[::-1]
    fig = go.Figure(go.Bar(x=d[delta], y=d[label].astype(str), orientation="h", marker_color=[GOOD if v >= 0 else BAD for v in d[delta]],
                           text=[money(v) for v in d[delta]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>%{text}<extra></extra>"))
    lo, hi = min(0.0, float(d[delta].min())) * 1.4, max(0.0, float(d[delta].max())) * 1.4
    if hi == 0:
        hi = abs(lo) * 0.03
    fig.update_xaxes(visible=False, range=[lo, hi])
    out = style(fig, title, height or max(240, 34 * len(d) + 70))
    out.update_layout(margin=dict(l=8, r=70, t=48, b=8))
    return out


def _wrap(label: str, n: int = 13) -> str:
    words, lines, cur = str(label).split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return "<br>".join(lines + [cur])


def waterfall(df: pd.DataFrame, label: str, start_label: str, start: float, end_label: str, end: float, title: str, height: int | None = None) -> go.Figure:
    """Horizontal waterfall (labels stay readable for any number of bars)."""
    labels = [str(start_label)] + df[label].astype(str).tolist() + [str(end_label)]
    vals = [start] + df["delta"].tolist() + [end]
    fig = go.Figure(go.Waterfall(orientation="h", y=labels, x=vals, measure=["absolute"] + ["relative"] * len(df) + ["total"],
                                 text=[money(start)] + [money(v) for v in df["delta"]] + [money(end)], textposition="outside",
                                 increasing=dict(marker_color=GOOD), decreasing=dict(marker_color=BAD), totals=dict(marker_color=ACCENT),
                                 connector=dict(line=dict(color=GRID)), hovertemplate="%{y}<br>%{text}<extra></extra>"))
    run = np.cumsum([start] + df["delta"].tolist())
    lo = max(0.0, float(min(run.min(), end)) * 0.93)
    hi = float(max(run.max(), end)) * 1.09
    ticks, txt = _ticks(hi, "money", lo)
    out = style(fig, title, height or 80 + 36 * len(labels))
    out.update_yaxes(autorange="reversed", showgrid=False)
    out.update_xaxes(tickvals=ticks, ticktext=txt, range=[lo, hi], showgrid=True, gridcolor=GRID)
    out.update_layout(margin=dict(l=8, r=40, t=48, b=8))
    return out


def forecast(history: pd.Series, table: pd.DataFrame, title: str, kind: str = "money", tail: int = 90) -> go.Figure:
    h = history.tail(tail)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=table["date"], y=table["hi95"], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=table["date"], y=table["lo95"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(11,110,110,0.10)", name="95% range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=table["date"], y=table["hi80"], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=table["date"], y=table["lo80"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(11,110,110,0.22)", name="80% range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=h.index, y=h.values, mode="lines", line=dict(color=INK, width=1.8), name="Actual", hovertemplate=_hover(kind)))
    fig.add_trace(go.Scatter(x=table["date"], y=table["yhat"], mode="lines", line=dict(color=ACCENT, width=2.2), name="Forecast", hovertemplate=_hover(kind)))
    fig.update_layout(showlegend=True)
    top = float(max(h.max(), table["hi95"].max()))
    return style(fig, title, 380, kind, (0.0, top))


def anomalies(series: pd.Series, an: pd.DataFrame, title: str = "Daily revenue with unusual days") -> go.Figure:
    fig = go.Figure(go.Scatter(x=series.index, y=series.values, mode="lines", line=dict(color=ACCENT, width=1.5), hovertemplate=_hover("money")))
    if len(an):
        fig.add_trace(go.Scatter(x=an["date"], y=an["actual"], mode="markers", marker=dict(color=BAD, size=10, line=dict(color="white", width=1.5)),
                                 text=[f"{k.title()}: {pct(d, 0, True)} vs normal" for k, d in zip(an["kind"], an["deviation_pct"])],
                                 hovertemplate="%{x|%d %b %Y}<br>%{text}<extra></extra>"))
    return style(fig, title, 340, "money", (min(0.0, float(series.min())), float(series.max())))


def scatter(df: pd.DataFrame, x: str, y: str, label: str, title: str, flag: str | None = None, avg_y: float | None = None) -> go.Figure:
    colors = [BAD if (flag and f == "High sales, thin margin") else (GOOD if (flag and f == "Low sales, rich margin") else ACCENT) for f in (df[flag] if flag else [""] * len(df))]
    fig = go.Figure(go.Scatter(x=df[x], y=df[y], mode="markers+text", text=df[label].astype(str), textposition="top center", textfont=dict(size=10, color=MUTED),
                               marker=dict(size=12, color=colors, line=dict(color="white", width=1)),
                               hovertemplate="%{text}<br>Revenue %{x:,.0f}<br>Margin %{y:.1f}%<extra></extra>"))
    if avg_y is not None:
        fig.add_hline(y=avg_y, line=dict(color=MUTED, dash="dot"), annotation_text=f"overall margin {avg_y:.1f}%", annotation_position="bottom right")
    fig.update_xaxes(title="Revenue", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title="Gross margin %")
    return style(fig, title, 440)


def from_result(res, ctx) -> go.Figure | None:
    """Build the chart that goes with a ToolResult (None when there is nothing to draw)."""
    ch, t = res.chart, res.table
    if not ch or not res.ok:
        return None
    kind = METRICS.get(res.args.get("metric", "revenue"), METRICS["revenue"]).kind
    typ = ch["type"]
    if typ == "bar" and t is not None and ch["x"] in t.columns and ch["y"] in t.columns:
        k = "pct" if ch["y"] in ("pct_change", "share_of_revenue") else kind
        if ch["y"] == "delta":
            return delta_bars(t, ch["x"], "delta", ch["title"])
        if ch["x"] in ("month", "week", "day", "quarter", "year"):
            return bar(t, ch["x"], ch["y"], ch["title"], k, horizontal=False)
        return bar(t, ch["x"], ch["y"], ch["title"], k)
    if typ == "line" and t is not None:
        return line(t, ch["x"], ch["y"], ch["title"], kind, smooth=7 if ch["x"] == "day" else None)
    if typ == "waterfall" and t is not None and ch["x"] in t.columns:
        top = t[~t[ch["x"]].astype(str).str.startswith("All other")].head(6)
        return waterfall(top, ch["x"], res.facts.get("baseline", "Before"), res.facts["base_value"], res.facts.get("period", "After"), res.facts["cur_value"], ch["title"])
    if typ == "forecast" and t is not None:
        hist = res.extra_tables.get("Recent history")
        s = hist.set_index("date")["actual"] if hist is not None else pd.Series(dtype=float)
        return forecast(s, t, ch["title"], "money" if kind == "money" else "int", tail=len(s))
    if typ == "anomalies":
        s, _ = ctx.series("revenue", "D")
        return anomalies(s, t if t is not None else pd.DataFrame(columns=["date", "actual", "kind", "deviation_pct"]))
    if typ == "scatter" and t is not None:
        return scatter(t, ch["x"], ch["y"], ch["label"], ch["title"], "flag", res.facts.get("overall_margin"))
    return None
