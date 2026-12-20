"""Renderers for 25 chart types with one consistent, restrained visual language (palette, theme, number formats)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from . import palettes as P
from .compile import Result
from .spec import ChartSpec

MAX_SERIES = 12
NO_LEGEND = {"funnel", "waterfall", "table", "sankey", "heatmap", "box", "violin", "slope", "gauge", "kpi", "lollipop", "density2d", "calendar_heatmap", "treemap", "sunburst", "pie", "donut"}


def _rgba(hex_: str, a: float) -> str:
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def nice_ticks(lo: float, hi: float, n: int = 5) -> np.ndarray:
    span = max(hi - lo, 1e-9)
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), raw)
    return np.arange(math.floor(lo / step) * step, hi + step * 0.5, step)


class Ctx:
    def __init__(self, spec: ChartSpec, res: Result):
        self.spec, self.res, self.d = spec, res, res.data
        self.th, self.pal = P.theme(spec.theme), P.palette(spec.palette)
        self.seq = P.sequential(spec.theme, spec.palette)
        if spec.theme == "dark" and spec.palette == "insightflow":
            self.pal = P.PALETTES["midnight"]

    def fmt(self, v) -> str:
        return P.fmt_value(v, self.spec.number_format)

    def c(self, i: int) -> str:
        return self.pal[i % len(self.pal)]

    @property
    def labels(self) -> bool:
        return self.spec.show_labels if self.spec.show_labels is not None else len(self.d) <= 14

    def series(self):
        d, spec = self.d, self.spec
        if spec.color and "color" in d.columns:
            order = d.groupby("color")["y0"].sum().sort_values(ascending=False).index.tolist()
            if len(order) > MAX_SERIES:
                self.res.notes.append(f"Showing the {MAX_SERIES} largest of {len(order)} groups.")
                order = order[:MAX_SERIES]
            return [(str(k), d[d["color"] == k], "y0") for k in order]
        if len(spec.y) > 1:
            return [(self.res.y_labels[i], d, f"y{i}") for i in range(len(spec.y))]
        return [(self.res.y_labels[0] if self.res.y_labels else "value", d, "y0")]

    def hl_colors(self, xs, base: str) -> list[str]:
        h = self.spec.highlight
        if not h:
            return [base] * len(xs)
        return [base if str(x).lower() == h.lower() else _rgba(self.th["muted"], 0.35) for x in xs]


def _bar_kwargs(ctx, color):
    return dict(marker=dict(color=color, cornerradius=5, line=dict(width=0)))


def r_bar(ctx: Ctx, lollipop: bool = False) -> go.Figure:
    spec, d = ctx.spec, ctx.d
    xs = d["x"].astype(str)
    horiz = spec.orientation == "h" or (spec.orientation == "auto" and (xs.str.len().max() > 11 or xs.nunique() > 8) and ctx.res.x_kind != "datetime")
    fig = go.Figure()
    ser = ctx.series()
    pct = spec.stack == "percent"
    totals = d.groupby("x")["y0"].sum() if spec.color else None
    for i, (name, g, col) in enumerate(ser):
        y = g[col].astype(float)
        if pct and totals is not None:
            y = y / g["x"].map(totals).replace(0, np.nan) * 100
        colors = ctx.hl_colors(g["x"], ctx.c(i)) if len(ser) == 1 else ctx.c(i)
        text = [("%.0f%%" % v if pct else ctx.fmt(v)) for v in y] if ctx.labels else None
        kw = dict(name=name, text=text, textposition="auto" if spec.stack != "none" else "outside", cliponaxis=False, textfont=dict(size=11, color=ctx.th["fg"]),
                  hovertemplate="%{y}<br>%{customdata}<extra>" + name + "</extra>" if not horiz else "%{x}<br>%{customdata}<extra>" + name + "</extra>",
                  customdata=[ctx.fmt(v) for v in g[col]])
        if lollipop:
            fig.add_trace(go.Bar(**({"y": g["x"].astype(str), "x": y, "orientation": "h"} if horiz else {"x": g["x"].astype(str), "y": y}), width=0.06,
                                 marker=dict(color=colors), name=name, showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(**({"y": g["x"].astype(str), "x": y} if horiz else {"x": g["x"].astype(str), "y": y}), mode="markers+text" if ctx.labels else "markers",
                                     marker=dict(size=13, color=colors, line=dict(color="white", width=1.5)), cliponaxis=False, text=text, textposition="middle right" if horiz else "top center",
                                     name=name, customdata=kw["customdata"], hovertemplate=kw["hovertemplate"]))
            continue
        try:
            tr = go.Bar(**({"y": g["x"].astype(str), "x": y, "orientation": "h"} if horiz else {"x": g["x"].astype(str), "y": y}), marker=dict(color=colors, cornerradius=5), **kw)
        except ValueError:
            tr = go.Bar(**({"y": g["x"].astype(str), "x": y, "orientation": "h"} if horiz else {"x": g["x"].astype(str), "y": y}), marker=dict(color=colors), **kw)
        fig.add_trace(tr)
    fig.update_layout(barmode="stack" if spec.stack in ("stacked", "percent") else "group", bargap=0.28)
    vmax = float((d.groupby("x")["y0"].sum() if spec.stack != "none" and spec.color else d[[c for c in d.columns if c.startswith("y")]]).max().max()) if len(d) else 1.0
    vmin = float(d[[c for c in d.columns if c.startswith("y")]].min().min()) if len(d) else 0.0
    ctx.axis_vals = (min(0.0, vmin), 100.0 if pct else vmax, horiz)
    if horiz:
        fig.update_yaxes(autorange="reversed")
    return fig


def r_line(ctx: Ctx, area: bool = False) -> go.Figure:
    spec, d = ctx.spec, ctx.d
    fig = go.Figure()
    ser = ctx.series()
    for i, (name, g, col) in enumerate(ser):
        g = g.sort_values("x")
        c = ctx.c(i)
        kw = dict(x=g["x"], y=g[col], name=name, mode="lines+markers" if len(g) <= 40 else "lines", line=dict(color=c, width=2.6, shape="spline" if spec.smooth else "linear"),
                  marker=dict(size=6, color=c, line=dict(color="white", width=1)), customdata=[ctx.fmt(v) for v in g[col]],
                  hovertemplate="%{x}<br>%{customdata}<extra>" + name + "</extra>")
        if area:
            kw.update(fill="tozeroy" if spec.stack == "none" else "tonexty", fillcolor=_rgba(c, 0.22 if spec.stack == "none" else 0.55))
            if spec.stack != "none":
                kw["stackgroup"] = "one"
                if spec.stack == "percent":
                    kw["groupnorm"] = "percent"
        fig.add_trace(go.Scatter(**kw))
        if spec.trendline and len(g) >= 4:
            xn = pd.to_numeric(pd.to_datetime(g["x"]).astype("int64") if pd.api.types.is_datetime64_any_dtype(g["x"]) else g["x"], errors="coerce").to_numpy(float)
            ok = ~np.isnan(xn) & ~np.isnan(g[col].to_numpy(float))
            if ok.sum() >= 4:
                m, b = np.polyfit(xn[ok], g[col].to_numpy(float)[ok], 1)
                fig.add_trace(go.Scatter(x=g["x"], y=m * xn + b, mode="lines", line=dict(color=c, width=1.6, dash="dash"), name=f"Trend ({name})", hoverinfo="skip"))
        if len(ser) == 1 and len(g) >= 3:
            last = g.iloc[-1]
            fig.add_annotation(x=last["x"], y=last[col], text=f"<b>{ctx.fmt(last[col])}</b>", showarrow=False, xanchor="left", xshift=8, font=dict(color=c, size=12))
    ys = d[[c for c in d.columns if c.startswith("y")]]
    ctx.axis_vals = (0.0 if (area or ys.min().min() >= 0) else float(ys.min().min()), float(ys.max().max()), False)
    return fig


def r_scatter(ctx: Ctx, bubble: bool = False) -> go.Figure:
    spec, d = ctx.spec, ctx.d
    fig = go.Figure()
    groups = [(None, d)] if "color" not in d.columns or d["color"].nunique() > 25 or spec.detail else [(k, g) for k, g in d.groupby("color")]
    if spec.detail and "color" in d.columns:
        groups = [(None, d)]
    size = None
    if bubble and "size" in d.columns:
        s = d["size"].astype(float).abs()
        size = 8 + 38 * (s - s.min()) / (s.max() - s.min() + 1e-9)
    for i, (k, g) in enumerate(groups):
        sz = size.loc[g.index] if size is not None else 10
        lab = None
        if spec.detail and "color" in g.columns:
            lab = g["color"].astype(str).where(pd.Series(True, index=g.index) if len(g) <= 10 else ((g["x"] - g["x"].mean()) / (g["x"].std() or 1)).abs().add(((g["y0"] - g["y0"].mean()) / (g["y0"].std() or 1)).abs()).rank(ascending=False) <= 7, "")
        fig.add_trace(go.Scatter(x=g["x"], y=g["y0"], mode="markers+text" if lab is not None else "markers", name=str(k) if k is not None else ctx.res.y_labels[0],
                                 text=lab, textposition="top center", cliponaxis=False, textfont=dict(size=10, color=ctx.th["muted"]),
                                 marker=dict(size=sz, color=_rgba(ctx.c(i), 0.72 if len(g) > 300 else 0.85), line=dict(color="white", width=0.8)),
                                 hovertemplate=f"{ctx.res.x_label}: %{{x:,.2f}}<br>{ctx.res.y_labels[0]}: %{{y:,.2f}}" + ("<br>%{text}" if spec.detail else "") + "<extra></extra>"))
    if spec.trendline and len(d) >= 5:
        ok = d[["x", "y0"]].dropna().astype(float)
        m, b = np.polyfit(ok["x"], ok["y0"], 1)
        r = np.corrcoef(ok["x"], ok["y0"])[0, 1]
        xs = np.array([ok["x"].min(), ok["x"].max()])
        fig.add_trace(go.Scatter(x=xs, y=m * xs + b, mode="lines", line=dict(color=ctx.th["fg"], width=1.8, dash="dash"), name=f"Trend (r = {r:.2f})", hoverinfo="skip"))
        fig.update_layout(showlegend=True)
    fig.update_xaxes(title=ctx.res.x_label)
    ctx.axis_vals = None
    return fig


def _share(ctx: Ctx, hole: float) -> go.Figure:
    d = ctx.d.copy()
    if len(d) > 8:
        top, rest = d.head(7), d.iloc[7:]
        d = pd.concat([top, pd.DataFrame({"x": ["Other"], "y0": [rest["y0"].sum()]})], ignore_index=True)
        ctx.res.notes.append(f"{len(rest)} small slices grouped into 'Other'.")
    fig = go.Figure(go.Pie(labels=d["x"].astype(str), values=d["y0"].clip(lower=0), hole=hole, sort=False, direction="clockwise", textinfo="label+percent", textposition="outside",
                           marker=dict(colors=[ctx.c(i) for i in range(len(d))], line=dict(color=ctx.th["card"], width=2)), textfont=dict(color=ctx.th["fg"], size=12),
                           customdata=[ctx.fmt(v) for v in d["y0"]], hovertemplate="%{label}<br>%{customdata} (%{percent})<extra></extra>"))
    if hole:
        fig.add_annotation(text=f"<b>{ctx.fmt(d['y0'].sum())}</b><br><span style='font-size:11px'>total</span>", showarrow=False, font=dict(size=20, color=ctx.th["fg"]))
    ctx.axis_vals = None
    fig.update_layout(showlegend=False)
    return fig


def _hier(ctx: Ctx, kind: str) -> go.Figure:
    d = ctx.d.copy()
    d["x"] = d["x"].astype(str)
    path = ["x"] + (["x2"] if "x2" in d.columns else (["color"] if "color" in d.columns else []))
    for c in path:
        d[c] = d[c].astype(str)
    d = d[d["y0"] > 0]
    fn = px.treemap if kind == "treemap" else px.sunburst
    fig = fn(d, path=path, values="y0", color_discrete_sequence=ctx.pal)
    fig.update_traces(textinfo="label+percent root" if kind == "treemap" else "label+percent entry", marker=dict(line=dict(color=ctx.th["card"], width=2)),
                      hovertemplate="%{label}<br>%{value:,.0f}<extra></extra>", textfont=dict(size=13))
    ctx.axis_vals = None
    return fig


def r_heatmap(ctx: Ctx) -> go.Figure:
    d = ctx.d
    col = "x2" if "x2" in d.columns else "color"
    pv = d.pivot_table(index=col, columns="x", values="y0", aggfunc="sum")
    pv = pv.loc[pv.sum(axis=1).sort_values(ascending=False).index, pv.sum(axis=0).sort_values(ascending=False).index]
    z = pv.to_numpy(float)
    txt = [[ctx.fmt(v) if v == v else "" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(z=z, x=pv.columns.astype(str), y=pv.index.astype(str), colorscale=[[i / (len(ctx.seq) - 1), c] for i, c in enumerate(ctx.seq)],
                               text=txt, texttemplate="%{text}" if z.size <= 150 else None, textfont=dict(size=11), xgap=3, ygap=3, hoverongaps=False,
                               colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(color=ctx.th["muted"])), hovertemplate="%{x} · %{y}<br>%{text}<extra></extra>"))
    ctx.axis_vals = None
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    return fig


def r_hist(ctx: Ctx) -> go.Figure:
    spec, d = ctx.spec, ctx.d
    fig = go.Figure()
    groups = [(None, d)] if "color" not in d.columns or d["color"].nunique() > 6 else list(d.groupby("color"))
    for i, (k, g) in enumerate(groups):
        fig.add_trace(go.Histogram(x=g["x"], nbinsx=spec.bins or None, name=str(k) if k is not None else spec.x, marker=dict(color=_rgba(ctx.c(i), 0.8), line=dict(color=ctx.th["card"], width=1)),
                                   hovertemplate="%{x}<br>%{y} rows<extra></extra>"))
    fig.update_layout(barmode="overlay", bargap=0.04, showlegend=len(groups) > 1)
    x = d["x"].astype(float)
    for v, name, dash, pos in ((x.mean(), "mean", "dash", "top right"), (x.median(), "median", "dot", "top left")):
        fig.add_vline(x=v, line=dict(color=ctx.th["fg"], width=1.4, dash=dash), annotation_text=f"{name} {ctx.fmt(v)}", annotation_position=pos, annotation_font=dict(size=11, color=ctx.th["muted"]))
    fig.update_xaxes(title=spec.x)
    fig.update_yaxes(title="Rows")
    ctx.axis_vals = None
    return fig


def r_box(ctx: Ctx, violin: bool = False) -> go.Figure:
    d = ctx.d
    fig = go.Figure()
    cats = d["x"].astype(str).value_counts().head(15).index.tolist() if "x" in d.columns and ctx.spec.x else [None]
    for i, k in enumerate(cats):
        g = d if k is None else d[d["x"].astype(str) == k]
        c = ctx.c(i)
        if violin:
            fig.add_trace(go.Violin(y=g["y0"], name=k or ctx.res.y_labels[0], box_visible=True, meanline_visible=True, fillcolor=_rgba(c, 0.55), line=dict(color=c), points=False))
        else:
            fig.add_trace(go.Box(y=g["y0"], name=k or ctx.res.y_labels[0], marker=dict(color=c, size=4, opacity=0.55), line=dict(color=c, width=1.8), fillcolor=_rgba(c, 0.25), boxpoints="outliers"))
    fig.update_layout(showlegend=False)
    ctx.axis_vals = None
    return fig


def r_waterfall(ctx: Ctx) -> go.Figure:
    d = ctx.d
    vals = d["y0"].astype(float).tolist()
    fig = go.Figure(go.Waterfall(x=d["x"].astype(str).tolist() + ["Total"], y=vals + [0], measure=["relative"] * len(vals) + ["total"], text=[ctx.fmt(v) for v in vals] + [ctx.fmt(sum(vals))],
                                 textposition="outside", increasing=dict(marker=dict(color=ctx.c(0))), decreasing=dict(marker=dict(color="#B42318")), totals=dict(marker=dict(color=ctx.c(2))),
                                 connector=dict(line=dict(color=ctx.th["grid"]))))
    ctx.axis_vals = None
    return fig


def r_funnel(ctx: Ctx) -> go.Figure:
    d = ctx.d.sort_values("y0", ascending=False)
    fig = go.Figure(go.Funnel(y=d["x"].astype(str), x=d["y0"], text=[ctx.fmt(v) for v in d["y0"]], textinfo="text+percent initial", marker=dict(color=[ctx.c(i) for i in range(len(d))]), connector=dict(line=dict(color=ctx.th["grid"]))))
    ctx.axis_vals = None
    return fig


def r_radar(ctx: Ctx) -> go.Figure:
    d, spec = ctx.d, ctx.spec
    fig = go.Figure()
    if len(spec.y) > 1:
        ycols = [f"y{i}" for i in range(len(spec.y))]
        norm = d[ycols] / d[ycols].max().replace(0, 1)
        for i, (_, row) in enumerate(d.head(6).iterrows()):
            r = norm.loc[row.name].tolist()
            fig.add_trace(go.Scatterpolar(r=r + r[:1], theta=ctx.res.y_labels + ctx.res.y_labels[:1], fill="toself", name=str(row["x"]), line=dict(color=ctx.c(i), width=2.2), fillcolor=_rgba(ctx.c(i), 0.18)))
        ctx.res.notes.append("Each axis is scaled to its own maximum so different measures can share one chart.")
    else:
        cats = d["x"].astype(str).unique().tolist()
        for i, (k, g) in enumerate(d.groupby("color") if "color" in d.columns else [("value", d)]):
            m = g.set_index(g["x"].astype(str))["y0"].reindex(cats).fillna(0)
            r = (m / (d["y0"].max() or 1)).tolist()
            fig.add_trace(go.Scatterpolar(r=r + r[:1], theta=cats + cats[:1], fill="toself", name=str(k), line=dict(color=ctx.c(i), width=2.2), fillcolor=_rgba(ctx.c(i), 0.18)))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(visible=True, showticklabels=False, gridcolor=ctx.th["grid"]), angularaxis=dict(gridcolor=ctx.th["grid"])), showlegend=True)
    ctx.axis_vals = None
    return fig


def r_gauge(ctx: Ctx) -> go.Figure:
    d, spec = ctx.d, ctx.spec
    v = float(d["y0"].iloc[0]) if len(d) else 0.0
    tgt = spec.target or v * 1.2 or 1
    fig = go.Figure(go.Indicator(mode="gauge+number+delta", value=v, delta=dict(reference=tgt, relative=True, valueformat=".1%"), number=dict(valueformat=".3~s", font=dict(color=ctx.th["fg"])),
                                 gauge=dict(axis=dict(range=[0, max(tgt, v) * 1.25], tickcolor=ctx.th["muted"]), bar=dict(color=ctx.c(0), thickness=0.3), bgcolor=ctx.th["grid"], borderwidth=0,
                                            steps=[dict(range=[0, tgt * 0.6], color=_rgba("#B42318", 0.25)), dict(range=[tgt * 0.6, tgt * 0.9], color=_rgba("#E0A030", 0.3)),
                                                   dict(range=[tgt * 0.9, max(tgt, v) * 1.25], color=_rgba("#15803D", 0.25))], threshold=dict(line=dict(color=ctx.th["fg"], width=3), value=tgt))))
    ctx.axis_vals = None
    return fig


def r_pareto(ctx: Ctx) -> go.Figure:
    d = ctx.d.sort_values("y0", ascending=False).head(25)
    cum = d["y0"].cumsum() / d["y0"].sum() * 100
    fig = go.Figure()
    fig.add_trace(go.Bar(x=d["x"].astype(str), y=d["y0"], name=ctx.res.y_labels[0], marker=dict(color=ctx.c(0)), customdata=[ctx.fmt(v) for v in d["y0"]], hovertemplate="%{x}<br>%{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["x"].astype(str), y=cum, name="Cumulative %", yaxis="y2", mode="lines+markers", line=dict(color=ctx.c(1), width=2.4), marker=dict(size=6),
                             hovertemplate="%{x}<br>%{y:.0f}% of total<extra></extra>"))
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 105], ticksuffix="%", showgrid=False, tickfont=dict(color=ctx.th["muted"])), showlegend=True)
    fig.add_hline(y=80, line=dict(color=ctx.th["muted"], dash="dot", width=1), yref="y2", annotation_text="80%", annotation_position="top right")
    ctx.axis_vals = (0.0, float(d["y0"].max()), False)
    return fig


def r_kpi(ctx: Ctx) -> go.Figure:
    d = ctx.d
    v = float(d["y0"].iloc[-1]) if len(d) else 0.0
    fig = go.Figure()
    fig.add_annotation(text=ctx.res.y_labels[0], x=0.5, y=0.82, showarrow=False, font=dict(size=14, color=ctx.th["muted"]))
    fig.add_annotation(text=f"<b>{ctx.fmt(v)}</b>", x=0.5, y=0.48, showarrow=False, font=dict(size=54, color=ctx.th["fg"]))
    if len(d) >= 2 and float(d["y0"].iloc[-2]):
        pv = float(d["y0"].iloc[-2])
        ch = (v - pv) / abs(pv) * 100
        fig.add_annotation(text=f"{'▲' if ch >= 0 else '▼'} {abs(ch):.1f}% vs previous", x=0.5, y=0.14, showarrow=False, font=dict(size=16, color="#15803D" if ch >= 0 else "#B42318"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, range=[0, 1])
    ctx.axis_vals = None
    return fig


def r_table(ctx: Ctx) -> go.Figure:
    d = ctx.d.copy()
    rename = {"x": ctx.res.x_label or "x", "color": ctx.res.color_label or "group"}
    rename.update({f"y{i}": l for i, l in enumerate(ctx.res.y_labels)})
    d = d.rename(columns=rename).drop(columns=[c for c in ("xo",) if c in d.columns]).head(200)
    cells = [[ctx.fmt(v) if isinstance(v, (int, float, np.floating)) and not pd.isna(v) else ("" if pd.isna(v) else str(v)[:40]) for v in d[c]] for c in d.columns]
    fig = go.Figure(go.Table(header=dict(values=[f"<b>{c}</b>" for c in d.columns], fill_color=ctx.c(0), font=dict(color="white", size=12), align="left", height=30),
                             cells=dict(values=cells, align="left", height=26, font=dict(color=ctx.th["fg"], size=12), fill_color=[[ctx.th["card"] if i % 2 == 0 else _rgba(ctx.c(0), 0.06) for i in range(len(d))]])))
    ctx.axis_vals = None
    return fig


def r_calendar(ctx: Ctx) -> go.Figure:
    d = ctx.d.copy()
    d["x"] = pd.to_datetime(d["x"])
    d["week"] = d["x"] - pd.to_timedelta(d["x"].dt.weekday, unit="D")
    d["dow"] = d["x"].dt.weekday
    z = d.pivot_table(index="dow", columns="week", values="y0", aggfunc="sum").reindex(range(7))
    dates = d.pivot_table(index="dow", columns="week", values="x", aggfunc="first").reindex(range(7))
    hover = [[(f"{pd.Timestamp(dt):%d %b %Y}<br>{ctx.fmt(v)}" if pd.notna(dt) else "") for dt, v in zip(dr, zr)] for dr, zr in zip(dates.to_numpy(), z.to_numpy())]
    fig = go.Figure(go.Heatmap(z=z.to_numpy(float), x=z.columns, y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], colorscale=[[i / (len(ctx.seq) - 1), c] for i, c in enumerate(ctx.seq)], xgap=3, ygap=3,
                               hoverinfo="text", text=hover, colorbar=dict(thickness=10, outlinewidth=0), hoverongaps=False))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, tickformat="%b %Y")
    ctx.axis_vals = None
    return fig


def r_sankey(ctx: Ctx) -> go.Figure:
    d = ctx.d
    right = "x2" if "x2" in d.columns else "color"
    a, b = d["x"].astype(str).unique().tolist(), d[right].astype(str).unique().tolist()
    names = [f"{n}" for n in a] + [f"{n} " for n in b]
    idx = {n: i for i, n in enumerate(a)}
    idx2 = {n: len(a) + i for i, n in enumerate(b)}
    fig = go.Figure(go.Sankey(node=dict(label=names, color=[ctx.c(i) for i in range(len(a))] + [ctx.c(i + 2) for i in range(len(b))], pad=18, thickness=16, line=dict(width=0)),
                              link=dict(source=[idx[str(v)] for v in d["x"]], target=[idx2[str(v)] for v in d[right]], value=d["y0"].clip(lower=0),
                                        color=[_rgba(ctx.c(idx[str(v)] % len(ctx.pal)), 0.32) for v in d["x"]])))
    ctx.axis_vals = None
    return fig


def r_density(ctx: Ctx) -> go.Figure:
    d = ctx.d
    fig = go.Figure(go.Histogram2dContour(x=d["x"], y=d["y0"], colorscale=[[i / (len(ctx.seq) - 1), c] for i, c in enumerate(ctx.seq)], contours=dict(coloring="fill", showlines=False), ncontours=14,
                                          colorbar=dict(thickness=10, outlinewidth=0)))
    if len(d) <= 2500:
        fig.add_trace(go.Scatter(x=d["x"], y=d["y0"], mode="markers", marker=dict(size=3, color=_rgba(ctx.th["fg"], 0.25)), hoverinfo="skip", showlegend=False))
    fig.update_xaxes(title=ctx.res.x_label)
    ctx.axis_vals = None
    return fig


def r_slope(ctx: Ctx) -> go.Figure:
    d = ctx.d
    xs = d["x"].astype(str).unique().tolist()[:2]
    fig = go.Figure()
    for i, (k, g) in enumerate(d[d["x"].astype(str).isin(xs)].groupby("color") if "color" in d.columns else [("value", d)]):
        g = g.set_index(g["x"].astype(str)).reindex(xs)
        fig.add_trace(go.Scatter(x=xs, y=g["y0"], mode="lines+markers+text", line=dict(color=ctx.c(i), width=2.4), marker=dict(size=9, color=ctx.c(i)), name=str(k), text=[f"{k} · {ctx.fmt(v)}" if j == 0 else ctx.fmt(v) for j, v in enumerate(g["y0"])],
                                 textposition=["middle left", "middle right"], textfont=dict(size=11, color=ctx.th["fg"])))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(range=[-0.6, 1.6], showgrid=False)
    ctx.axis_vals = None
    return fig


RENDERERS = {"bar": r_bar, "lollipop": lambda c: r_bar(c, True), "line": r_line, "area": lambda c: r_line(c, True), "scatter": r_scatter, "bubble": lambda c: r_scatter(c, True),
             "pie": lambda c: _share(c, 0.0), "donut": lambda c: _share(c, 0.58), "treemap": lambda c: _hier(c, "treemap"), "sunburst": lambda c: _hier(c, "sunburst"),
             "heatmap": r_heatmap, "histogram": r_hist, "box": r_box, "violin": lambda c: r_box(c, True), "waterfall": r_waterfall, "funnel": r_funnel, "radar": r_radar,
             "gauge": r_gauge, "pareto": r_pareto, "kpi": r_kpi, "table": r_table, "calendar_heatmap": r_calendar, "sankey": r_sankey, "density2d": r_density, "slope": r_slope}


def auto_title(spec: ChartSpec, res: Result) -> str:
    y = res.y_labels[0] if res.y_labels else ""
    if spec.type in ("histogram", "density2d"):
        return f"Distribution of {spec.x}"
    if spec.type in ("kpi", "gauge"):
        return y
    if spec.type in ("scatter", "bubble"):
        t = f"{y} vs {res.x_label}" + (f" by {spec.detail}" if spec.detail else "")
        return t + (f" (size: {spec.size.label or spec.size.field})" if spec.type == "bubble" and spec.size else "")
    if spec.type in ("box", "violin"):
        return f"Distribution of {y}" + (f" by {res.x_label}" if res.x_label else "")
    by = res.x_label if res.x_label else ""
    if res.grain and res.x_kind == "datetime":
        by = f"{by} ({res.grain})"
    t = f"{y} by {by}" if by else y
    if spec.color:
        t += f" and {spec.color}"
    return t


def finish(fig: go.Figure, ctx: Ctx) -> None:
    spec, res, th = ctx.spec, ctx.res, ctx.th
    sub = spec.subtitle
    if sub is None:
        bits = [f"{f.field} {dict(eq='=', ne='≠', gt='>', gte='≥', lt='<', lte='≤', between='between', contains='contains', **{'in': 'in', 'not_in': 'not in'}).get(f.op, f.op)} "
                f"{', '.join(map(str, f.value)) if isinstance(f.value, (list, tuple)) else f.value if f.value is not None else ''}".strip() for f in spec.filters]
        bits += res.notes[:1]
        sub = " · ".join(bits) or None
    title = spec.title if spec.title is not None else auto_title(spec, res)
    legend_on = spec.show_legend if spec.show_legend is not None else (len(fig.data) > 1 and spec.type not in NO_LEGEND)
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", x=0, xanchor="left", font=dict(size=18, color=th["fg"]), subtitle=dict(text=sub or "", font=dict(size=12, color=th["muted"]))) if title else None,
        font=dict(family=P.FONT, color=th["fg"], size=12), paper_bgcolor=th["paper"], plot_bgcolor=th["plot"],
        margin=dict(l=16, r=28, t=(106 if legend_on else 84) if title else (50 if legend_on else 24), b=16),
        hoverlabel=dict(font_family=P.FONT, bgcolor=th["card"], font_color=th["fg"], bordercolor=th["grid"]),
        showlegend=legend_on, legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, font=dict(size=12, color=th["muted"]), title=None))
    fig.update_xaxes(linecolor=th["grid"], gridcolor=th["grid"], tickfont=dict(color=th["muted"]), title_font=dict(color=th["muted"]), automargin=True)
    fig.update_yaxes(linecolor="rgba(0,0,0,0)", gridcolor=th["grid"], zeroline=False, tickfont=dict(color=th["muted"]), title_font=dict(color=th["muted"]), automargin=True)
    if spec.type in ("bar", "line", "area", "lollipop", "pareto", "waterfall", "histogram", "box", "violin", "scatter", "bubble", "slope"):
        fig.update_xaxes(showgrid=False) if spec.type not in ("scatter", "bubble", "histogram") else None
    if spec.x_title or spec.y_title:
        fig.update_xaxes(title=spec.x_title) if spec.x_title else None
        fig.update_yaxes(title=spec.y_title) if spec.y_title else None
    av = getattr(ctx, "axis_vals", None)
    if av and not spec.log_y:
        lo, hi, horiz = av
        if hi > lo:
            pad = hi * 1.16 if ctx.labels and horiz else hi * 1.08
            ticks = nice_ticks(lo, pad)
            axis = dict(tickvals=ticks, ticktext=[("%d%%" % t) if spec.stack == "percent" else ctx.fmt(t) for t in ticks], range=[lo, ticks[-1]], showgrid=True)
            fig.update_layout(**({"xaxis": axis} if horiz else {"yaxis": axis}))
            if horiz:
                fig.update_yaxes(showgrid=False)
    if spec.log_y:
        fig.update_layout(**({"xaxis": dict(type="log")} if (av and av[2]) else {"yaxis": dict(type="log")}))
    if spec.target is not None and spec.type in ("bar", "line", "area", "lollipop"):
        horiz = bool(av and av[2])
        (fig.add_vline if horiz else fig.add_hline)(**({"x": spec.target} if horiz else {"y": spec.target}), line=dict(color="#B42318", width=1.6, dash="dash"),
                                                     annotation_text=f"Target {ctx.fmt(spec.target)}", annotation_font=dict(color="#B42318", size=11))


def render(spec: ChartSpec, res: Result) -> go.Figure:
    ctx = Ctx(spec, res)
    if res.data.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data matches this selection.", showarrow=False, font=dict(size=16, color=ctx.th["muted"]))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        ctx.axis_vals = None
        finish(fig, ctx)
        return fig
    fig = RENDERERS[spec.type](ctx)
    finish(fig, ctx)
    return fig
