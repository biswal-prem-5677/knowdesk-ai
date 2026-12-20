"""Presentation and dashboard export: editable PowerPoint (native charts) and a self-contained interactive HTML deck."""
from __future__ import annotations

import html
import io
from datetime import date

import numpy as np
import pandas as pd

from . import compile as cp
from . import palettes as P
from . import render as rd
from .insights import Insight
from .spec import ChartSpec
from .table import DataTable


def takeaway(spec: ChartSpec, res) -> list[str]:
    d, f = res.data, (lambda v: P.fmt_value(v, spec.number_format))
    if d.empty or "y0" not in d.columns:
        return ["No rows match this selection."]
    y = res.y_labels[0].lower() if res.y_labels else "value"
    t = spec.type
    if t in ("bar", "lollipop", "pareto", "funnel", "pie", "donut", "treemap", "sunburst", "waterfall", "radar", "slope") and "x" in d.columns:
        g = d.groupby("x")["y0"].sum().sort_values(ascending=False)
        tot = g.sum()
        out = [f"{g.index[0]} leads with {f(g.iloc[0])}" + (f" ({g.iloc[0] / tot:.0%} of the total)." if tot > 0 and spec.y and spec.y[0].agg in ("sum", "count") else ".")]
        if len(g) > 1:
            out.append(f"{g.index[-1]} is lowest at {f(g.iloc[-1])}.")
        if len(g) >= 4 and tot > 0 and spec.y and spec.y[0].agg in ("sum", "count"):
            out.append(f"The top {min(3, len(g))} account for {g.head(3).sum() / tot:.0%}.")
        return out
    if t in ("line", "area", "kpi", "calendar_heatmap") and "x" in d.columns:
        s = d.groupby("x")["y0"].sum().sort_index()
        out = []
        if len(s) >= 2 and s.iloc[0]:
            out.append(f"{y.capitalize()} went from {f(s.iloc[0])} to {f(s.iloc[-1])} ({(s.iloc[-1] - s.iloc[0]) / abs(s.iloc[0]):+.0%}).")
        out.append(f"Peak: {f(s.max())} at {pd.Timestamp(s.idxmax()):%b %Y}." if pd.api.types.is_datetime64_any_dtype(s.index) else f"Peak: {f(s.max())} at {s.idxmax()}.")
        return out
    if t in ("scatter", "bubble") and len(d) >= 5:
        r = float(np.corrcoef(d["x"].astype(float), d["y0"].astype(float))[0, 1])
        return [f"Correlation between the two measures is {r:+.2f} across {len(d):,} points."]
    if t in ("histogram", "box", "violin", "density2d"):
        v = d["x"] if t in ("histogram", "density2d") else d["y0"]
        v = v.astype(float)
        return [f"Typical (median) value is {f(v.median())}; average {f(v.mean())}; range {f(v.min())} to {f(v.max())}."]
    if t == "heatmap" and {"x", "y0"} <= set(d.columns):
        top = d.sort_values("y0", ascending=False).iloc[0]
        return [f"Strongest cell: {top['x']} · {top.get('x2', top.get('color', ''))} at {f(top['y0'])}."]
    return [f"{len(d):,} rows shown."]


def _fig(spec: ChartSpec, table: DataTable):
    res = cp.run(spec, table)
    return rd.render(spec, res), res


# ---------------------------------------------------------------------------- HTML
def build_html(title: str, slides: list[dict], table: DataTable, subtitle: str = "") -> str:
    """Single self-contained file: no external requests (Plotly is embedded), keyboard navigation, prints one slide per page."""
    from plotly.offline import get_plotlyjs
    secs = []
    for i, s in enumerate(slides):
        body = ""
        if s["kind"] == "chart":
            spec = ChartSpec.from_dict(s["spec"])
            fig, res = _fig(spec, table)
            fig.update_layout(height=470, margin=dict(t=70))
            tk = "".join(f"<li>{html.escape(x)}</li>" for x in (s.get("bullets") or takeaway(spec, res)))
            body = f"<div class='chart'>{fig.to_html(full_html=False, include_plotlyjs=False, config={'displayModeBar': False}, div_id=f'c{i}')}</div><aside><h4>What this shows</h4><ul>{tk}</ul></aside>"
        elif s["kind"] in ("text", "insights"):
            body = "<div class='wide'><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in s.get("bullets", [])) + "</ul></div>"
        elif s["kind"] == "title":
            body = f"<div class='hero'><h1>{html.escape(s['title'])}</h1><p>{html.escape(s.get('subtitle', ''))}</p></div>"
        head = "" if s["kind"] == "title" else f"<h2>{html.escape(s['title'])}</h2>"
        secs.append(f"<section class='slide{' active' if i == 0 else ''}'>{head}{body}<footer>{html.escape(title)} · {i + 1}/{len(slides)}</footer></section>")
    css = ("body{margin:0;background:#EFEBE2;font-family:'IBM Plex Sans','Segoe UI',Arial,sans-serif;color:#1B2430}.slide{display:none;box-sizing:border-box;width:min(1280px,100vw);min-height:100vh;margin:0 auto;padding:34px 48px;background:#F7F5F0;position:relative}"
           ".slide.active{display:block}h1{font:600 54px Georgia,serif;margin:18vh 0 8px}h2{font:600 30px Georgia,serif;margin:0 0 14px}.hero p{font-size:20px;color:#5B6675}.chart{width:68%;float:left}aside{width:28%;float:right;background:#fff;border:1px solid #E4DFD3;border-radius:12px;padding:6px 18px}"
           "aside li,.wide li{margin:10px 0;line-height:1.45;font-size:17px}.wide{max-width:900px}footer{position:absolute;bottom:14px;left:48px;color:#5B6675;font-size:12px}.nav{position:fixed;bottom:10px;right:16px;color:#5B6675;font-size:12px}"
           "@media print{.slide{display:block!important;page-break-after:always;min-height:auto}.nav{display:none}}")
    js = "var i=0,s=document.querySelectorAll('.slide');function go(n){i=Math.max(0,Math.min(s.length-1,n));s.forEach((e,k)=>e.classList.toggle('active',k==i));window.dispatchEvent(new Event('resize'))}document.addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key))go(i+1);if(['ArrowLeft','PageUp'].includes(e.key))go(i-1)});"
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{css}</style><script>{get_plotlyjs()}</script></head><body>{''.join(secs)}<div class='nav'>← → to navigate · Ctrl+P to print or save as PDF</div><script>{js}</script></body></html>"


# ---------------------------------------------------------------------------- PPTX
def _rgb(h: str):
    from pptx.dml.color import RGBColor
    return RGBColor.from_string(h.lstrip("#").upper())


def _numfmt(vmax: float) -> str:
    return '0.0,,"M"' if vmax >= 1e7 else '0.0,"K"' if vmax >= 1e4 else '#,##0.##'


def _cats(res) -> list[str]:
    x = res.data["x"]
    if pd.api.types.is_datetime64_any_dtype(x):
        fm = {"month": "%b %Y", "quarter": "%b %Y", "year": "%Y", "week": "%d %b", "day": "%d %b"}.get(res.grain or "day", "%d %b %Y")
        return [pd.Timestamp(v).strftime(fm) for v in x]
    return [str(v) for v in x]


def _add_native_chart(slide, spec: ChartSpec, res, pal: list[str], th: dict, box) -> bool:
    from pptx.chart.data import BubbleChartData, CategoryChartData, XyChartData
    from pptx.enum.chart import XL_CHART_TYPE as T, XL_LEGEND_POSITION
    from pptx.util import Pt
    d, t = res.data, spec.type
    if d.empty or "y0" not in d.columns:
        return False
    x0, y0, w, h = box
    n_x = d["x"].nunique() if "x" in d.columns else 0
    if t in ("scatter", "bubble"):
        cd = BubbleChartData() if t == "bubble" and "size" in d.columns else XyChartData()
        ser = cd.add_series(spec.detail or "points")
        for _, r in d.iterrows():
            (ser.add_data_point(float(r["x"]), float(r["y0"]), float(abs(r["size"]))) if isinstance(cd, BubbleChartData) else ser.add_data_point(float(r["x"]), float(r["y0"])))
        gf = slide.shapes.add_chart(T.BUBBLE if isinstance(cd, BubbleChartData) else T.XY_SCATTER, x0, y0, w, h, cd)
        ch = gf.chart
        ch.has_legend = False
        s = ch.plots[0].series[0]
        s.format.fill.solid(); s.format.fill.fore_color.rgb = _rgb(pal[0])
        _style_axes(ch, th)
        return True
    if t not in ("bar", "lollipop", "pareto", "funnel", "line", "area", "pie", "donut", "radar") or "x" not in d.columns:
        return False
    cd = CategoryChartData()
    if spec.color and "color" in d.columns:
        order = d.groupby("color")["y0"].sum().sort_values(ascending=False).index.tolist()[:8]
        pv = d.pivot_table(index="x", columns="color", values="y0", aggfunc="sum").reindex(d["x"].drop_duplicates()).fillna(0)
        cats = [str(v) if not isinstance(v, pd.Timestamp) else v.strftime("%b %Y") for v in pv.index]
        cd.categories = cats
        for k in order:
            cd.add_series(str(k), [float(v) for v in pv[k]])
    else:
        cats = _cats(res)
        cd.categories = cats
        for i, lab in enumerate(res.y_labels or ["value"]):
            cd.add_series(lab, [float(v) if pd.notna(v) else 0.0 for v in d[f"y{i}"]])
    horiz = t in ("funnel",) or (t in ("bar", "lollipop", "pareto") and (spec.orientation == "h" or (spec.orientation == "auto" and (max(len(c) for c in cats) > 11 or n_x > 8))))
    pct, stack = spec.stack == "percent", spec.stack in ("stacked", "percent")
    kind = {"line": T.LINE_MARKERS, "area": T.AREA_STACKED if stack else T.AREA, "pie": T.PIE, "donut": T.DOUGHNUT, "radar": T.RADAR_FILLED}.get(t)
    if kind is None:
        kind = (T.BAR_STACKED_100 if pct else T.BAR_STACKED if stack else T.BAR_CLUSTERED) if horiz else (T.COLUMN_STACKED_100 if pct else T.COLUMN_STACKED if stack else T.COLUMN_CLUSTERED)
    gf = slide.shapes.add_chart(kind, x0, y0, w, h, cd)
    ch = gf.chart
    ch.font.size = Pt(12)
    ch.font.color.rgb = _rgb(th["fg"])
    multi = len(list(ch.plots[0].series)) > 1
    ch.has_legend = multi or t in ("pie", "donut")
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
    plot = ch.plots[0]
    vmax = float(d[[c for c in d.columns if c.startswith("y")]].abs().max().max() or 1)
    if t in ("pie", "donut"):
        for i, pt in enumerate(plot.series[0].points):
            pt.format.fill.solid(); pt.format.fill.fore_color.rgb = _rgb(pal[i % len(pal)])
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.show_percentage, dl.show_value, dl.show_category_name = True, False, False
        dl.number_format, dl.number_format_is_linked = "0%", False
        dl.font.size = Pt(12)
        return True
    for i, s in enumerate(plot.series):
        c = _rgb(pal[i % len(pal)])
        if t == "line":
            s.format.line.color.rgb = c
            s.format.line.width = Pt(2.5)
            s.smooth = bool(spec.smooth)
        elif t == "radar":
            s.format.line.color.rgb = c
        else:
            s.format.fill.solid(); s.format.fill.fore_color.rgb = c
    if t in ("bar", "lollipop", "pareto", "funnel", "area"):
        try:
            plot.gap_width = 55
        except Exception:  # noqa: BLE001
            pass
    if n_x <= 12 and t != "radar" and not stack:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format, dl.number_format_is_linked = _numfmt(vmax), False
        dl.font.size = Pt(11)
    if t != "radar":
        _style_axes(ch, th)
        if horiz:                                              # largest bar on top, value axis kept at the bottom
            from pptx.enum.chart import XL_AXIS_CROSSES
            ch.category_axis.reverse_order = True
            ch.category_axis.crosses = XL_AXIS_CROSSES.MAXIMUM
        ch.value_axis.tick_labels.number_format, ch.value_axis.tick_labels.number_format_is_linked = _numfmt(vmax), False
    return True


def _style_axes(ch, th) -> None:
    from pptx.util import Pt
    for ax in (ch.value_axis, ch.category_axis):
        ax.tick_labels.font.size = Pt(11)
        ax.tick_labels.font.color.rgb = _rgb(th["muted"])
        ax.format.line.color.rgb = _rgb(th["grid"])
    ch.value_axis.has_major_gridlines = True
    ch.value_axis.major_gridlines.format.line.color.rgb = _rgb(th["grid"])
    ch.category_axis.has_major_gridlines = False


def build_pptx(title: str, slides: list[dict], table: DataTable, palette: str = "insightflow", theme: str = "cream", subtitle: str = "") -> bytes:
    from pptx import Presentation
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Emu, Inches, Pt
    th, pal = P.theme(theme), P.palette(palette)
    paper = "F7F5F0" if theme == "cream" else th["paper"].lstrip("#") if th["paper"].startswith("#") else "FFFFFF"
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]

    def text(slide, s, x, y, w, h, size=16, bold=False, color=None, font="Calibri", align=None, anchor=None):
        tb = slide.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        if anchor:
            tf.vertical_anchor = anchor
        lines = s if isinstance(s, list) else [s]
        for i, ln in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            r = p.add_run()
            r.text = ln
            r.font.size, r.font.bold, r.font.name = Pt(size), bold, font
            r.font.color.rgb = _rgb(color or th["fg"])
            if align:
                p.alignment = align
            p.space_after = Pt(9)
        return tb

    def base(kind_title: str | None, notes: str = ""):
        s = prs.slides.add_slide(blank)
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = _rgb(paper)
        if kind_title:
            bar = s.shapes.add_shape(1, Inches(0.6), Inches(0.5), Inches(0.09), Inches(0.62))
            bar.fill.solid(); bar.fill.fore_color.rgb = _rgb(pal[0]); bar.line.fill.background()
            text(s, kind_title, Inches(0.85), Inches(0.38), Inches(11.8), Inches(0.9), 30, True, font="Georgia", anchor=MSO_ANCHOR.MIDDLE)
        text(s, f"{title}", Inches(0.6), Inches(7.0), Inches(9), Inches(0.35), 11, color=th["muted"])
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    for i, sd in enumerate(slides):
        k = sd["kind"]
        if k == "title":
            s = prs.slides.add_slide(blank)
            s.background.fill.solid(); s.background.fill.fore_color.rgb = _rgb(pal[0] if theme != "dark" else "0F1B22")
            text(s, sd["title"], Inches(0.9), Inches(2.3), Inches(11.5), Inches(1.8), 48, True, "FFFFFF", "Georgia", anchor=MSO_ANCHOR.BOTTOM)
            text(s, sd.get("subtitle") or subtitle or f"Prepared {date.today():%d %B %Y}", Inches(0.9), Inches(4.3), Inches(11), Inches(1), 20, color="DCEBEA")
            continue
        if k in ("text", "insights"):
            s = base(sd["title"], sd.get("notes", ""))
            text(s, [f"•  {b}" for b in sd.get("bullets", [])][:7], Inches(0.9), Inches(1.6), Inches(11.4), Inches(5.2), 20)
            continue
        spec = ChartSpec.from_dict(sd["spec"])
        res = cp.run(spec, table)
        s = base(sd["title"], f"Source: {table.name}. Chart: {spec.type}. Rows used: {len(res.data):,}.")
        box = (Inches(0.6), Inches(1.45), Inches(8.3), Inches(5.35))
        ok = _add_native_chart(s, spec, res, pal, th, box)
        if not ok:
            d = res.data.drop(columns=[c for c in ("xo",) if c in res.data.columns]).head(8)
            rows, cols = len(d) + 1, len(d.columns)
            tbl = s.shapes.add_table(rows, cols, box[0], box[1], box[2], Inches(0.45) * rows).table
            for j, c in enumerate(d.columns):
                tbl.cell(0, j).text = str(c)
            for r_i, (_, r) in enumerate(d.iterrows(), start=1):
                for j, c in enumerate(d.columns):
                    v = r[c]
                    tbl.cell(r_i, j).text = P.fmt_value(v, spec.number_format) if isinstance(v, (int, float, np.floating)) and not pd.isna(v) else str(v)[:28]
            text(s, "This chart type is shown as a table here. The interactive version is in the HTML export.", box[0], Inches(6.5), box[2], Inches(0.4), 12, color=th["muted"])
        card = s.shapes.add_shape(1, Inches(9.2), Inches(1.45), Inches(3.55), Inches(5.35))
        card.fill.solid(); card.fill.fore_color.rgb = _rgb("FFFFFF" if theme != "dark" else th["card"].lstrip("#")); card.line.color.rgb = _rgb(th["grid"])
        text(s, "What this shows", Inches(9.4), Inches(1.6), Inches(3.2), Inches(0.5), 16, True, pal[0])
        text(s, [f"•  {b}" for b in (sd.get("bullets") or takeaway(spec, res))][:4], Inches(9.4), Inches(2.2), Inches(3.2), Inches(4.4), 15)
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------- deck assembly
def autodeck(table: DataTable, title: str, insights: list[Insight] | None = None, specs: list[tuple[str, ChartSpec]] | None = None) -> list[dict]:
    slides: list[dict] = [{"kind": "title", "title": title, "subtitle": f"{len(table.df):,} rows · {len(table.names)} columns · prepared {date.today():%d %B %Y}"}]
    if insights:
        slides.append({"kind": "insights", "title": "What stands out", "bullets": [f"{i.title}. {i.detail}" for i in insights[:5]]})
    charts = list(specs or [])
    for i in insights or []:
        if i.spec is not None and len(charts) < 6 and not any(i.spec.to_dict() == c.to_dict() for _, c in charts):
            charts.append((i.title, i.spec))
    for name, sp in charts[:6]:
        slides.append({"kind": "chart", "title": name, "spec": sp.to_dict()})
    if insights:
        steps = list(dict.fromkeys(i.next_step for i in insights if i.next_step))[:5]
        slides.append({"kind": "text", "title": "Recommended next steps", "bullets": steps})
        slides.append({"kind": "text", "title": "How sure are we?", "bullets": ["Each statistical finding is adjusted for the number of comparisons made (false discovery rate 1%).", "Findings describe associations in this data, not proven causes.", "Confirm with your own records before acting on any of them."]})
    return slides
