"""Shareable deliverables: a monthly business brief (PDF) and an Excel workbook. Numbers come from the same engine as the app."""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (HRFlowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)  # noqa: E402

from .fmt import change_pct, fmt_value, money, number, pct  # noqa: E402
from .metrics import METRICS  # noqa: E402
from .periods import Period, like_for_like  # noqa: E402
from .recommend import build_recommendations  # noqa: E402

INK, MUTED, ACCENT, PAPER = "#1B2430", "#5B6675", "#0B6E6E", "#F4F1EA"
GOOD, BAD = "#15803D", "#B42318"


def _fonts():
    base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    try:
        pdfmetrics.registerFont(TTFont("DV", str(base / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DV-B", str(base / "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFont(TTFont("DV-I", str(base / "DejaVuSans-Oblique.ttf")))
        pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")
        return "DV", "DV-B", "DV-I"
    except Exception:  # noqa: BLE001 - fall back to built-ins (the rupee sign will not render)
        return "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"


def _plt_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#CFC9BB",
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlecolor": INK})


def _png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _img(buf: io.BytesIO, width_mm: float = 172, max_h_mm: float = 80) -> Image:
    w, h = ImageReader(buf).getSize()
    buf.seek(0)
    wmm = width_mm
    hmm = wmm * h / w
    if hmm > max_h_mm:
        wmm, hmm = max_h_mm * w / h, max_h_mm
    return Image(buf, width=wmm * mm, height=hmm * mm)


def _axis_money(ax):
    ticks = ax.get_yticks()
    ax.set_yticks(ticks)
    ax.set_yticklabels([money(t) for t in ticks])


def _chart_monthly(ctx, period: Period) -> io.BytesIO:
    _plt_style()
    s, _ = ctx.series("revenue", "M")
    s = s.tail(14)
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    cols = [ACCENT if (d.year, d.month) == (period.start.year, period.start.month) else "#B7D8D5" for d in s.index]
    ax.bar([d.strftime("%b\n%y") for d in s.index], s.values, color=cols, width=0.7)
    ax.set_title("Revenue by month", loc="left", fontsize=10)
    ax.set_ylim(0, s.max() * 1.1)
    _axis_money(ax)
    ax.tick_params(labelsize=7)
    return _png(fig)


def _chart_drivers(rep) -> io.BytesIO | None:
    t = rep.contributions.get("product")
    if t is None or t.empty:
        return None
    t = t[~t["product"].astype(str).str.startswith("All other")].head(6).iloc[::-1]
    _plt_style()
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(t) + 0.8))
    ax.barh(t["product"].astype(str), t["delta"], color=[GOOD if v >= 0 else BAD for v in t["delta"]], height=0.6)
    ax.axvline(0, color="#CFC9BB", lw=0.8)
    ax.set_title("What moved revenue, by product", loc="left", fontsize=10)
    ticks = ax.get_xticks()
    ax.set_xticks(ticks)
    ax.set_xticklabels([money(x) for x in ticks])
    ax.tick_params(labelsize=7)
    return _png(fig)


def _chart_forecast(fc) -> io.BytesIO:
    _plt_style()
    h = fc.history.tail(90)
    t = fc.table
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.fill_between(t["date"], t["lo95"], t["hi95"], color=ACCENT, alpha=0.10, lw=0, label="95% range")
    ax.fill_between(t["date"], t["lo80"], t["hi80"], color=ACCENT, alpha=0.22, lw=0, label="80% range")
    ax.plot(h.index, h.values, color=INK, lw=1.1, label="Actual")
    ax.plot(t["date"], t["yhat"], color=ACCENT, lw=1.8, label="Forecast")
    ax.set_title("Daily revenue: recent actuals and the next 30 days", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=4)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_ylim(0, max(h.max(), t["hi95"].max()) * 1.12)
    _axis_money(ax)
    ax.tick_params(labelsize=7)
    return _png(fig)


def build_pdf(ctx, period: Period | None = None, business_name: str | None = None) -> bytes:
    F, FB, FI = _fonts()
    eng, name = ctx.engine, business_name or ctx.business_name
    cur0 = period or ctx.last_month()
    cur, base = like_for_like(cur0, eng.as_of)
    rep = ctx.drivers("revenue", cur, base)
    recs = build_recommendations(ctx, cur0, max_items=6)
    fc = ctx.forecast("revenue", "D", 30)
    ss = getattr(getattr(ctx, "session", None), "log_df", None)

    st = {
        "title": ParagraphStyle("t", fontName=FB, fontSize=21, leading=25, textColor=colors.HexColor(INK)),
        "sub": ParagraphStyle("s", fontName=F, fontSize=9.5, leading=13, textColor=colors.HexColor(MUTED)),
        "h": ParagraphStyle("h", fontName=FB, fontSize=12.5, leading=16, textColor=colors.HexColor(ACCENT), spaceBefore=12, spaceAfter=5),
        "p": ParagraphStyle("p", fontName=F, fontSize=9.3, leading=13.2, textColor=colors.HexColor(INK), alignment=TA_LEFT, spaceAfter=3),
        "b": ParagraphStyle("b", fontName=F, fontSize=9, leading=12.5, textColor=colors.HexColor(INK), leftIndent=11, bulletIndent=2, spaceAfter=1.5),
        "small": ParagraphStyle("sm", fontName=FI, fontSize=8, leading=11, textColor=colors.HexColor(MUTED), spaceAfter=3),
        "rt": ParagraphStyle("rt", fontName=FB, fontSize=10, leading=13.5, textColor=colors.HexColor(INK), spaceBefore=6, spaceAfter=1),
    }
    P = lambda txt, s="p": Paragraph(escape(txt), st[s])  # noqa: E731
    B = lambda txt: Paragraph(escape(txt), st["b"], bulletText="•")  # noqa: E731

    story = [Paragraph("Monthly business brief", st["title"]),
             Paragraph(escape(f"{name}  ·  {cur0.label}  ·  data through {eng.as_of:%d %b %Y}"), st["sub"]),
             Spacer(1, 4), HRFlowable(width="100%", thickness=1.4, color=colors.HexColor(ACCENT), spaceAfter=4)]

    keys = [k for k in ["revenue", "orders", "aov", "units", "customers", "profit", "margin_pct", "discount_rate"] if k in eng.available_metrics()]
    kc, kb = eng.kpis(cur, keys), eng.kpis(base, keys)
    rows = [["Measure", cur.label, base.label, "Change"]]
    chg_colors = []
    for i, k in enumerate(keys, start=1):
        m = METRICS[k]
        ch = (kc[k] - kb[k]) if m.kind == "pct" and kc[k] is not None and kb[k] is not None else change_pct(kc[k], kb[k])
        txt = "–" if ch is None else (f"{ch:+.1f} pts" if m.kind == "pct" else pct(ch, 1, True))
        rows.append([m.label, fmt_value(kc[k], m.kind), fmt_value(kb[k], m.kind), txt])
        good = None if ch is None or abs(ch) < 1e-9 else ((ch > 0) == m.good_when_up)
        chg_colors.append((i, GOOD if good else BAD if good is False else MUTED))
    tbl = Table(rows, colWidths=[56 * mm, 42 * mm, 42 * mm, 30 * mm], repeatRows=1)
    ts = [("FONT", (0, 0), (-1, -1), F, 8.8), ("FONT", (0, 0), (-1, 0), FB, 8.8), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(ACCENT)),
          ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(PAPER)]),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.HexColor("#CFC9BB"))]
    ts += [("TEXTCOLOR", (3, i), (3, i), colors.HexColor(c)) for i, c in chg_colors] + [("FONT", (3, i), (3, i), FB, 8.8) for i, _ in chg_colors]
    tbl.setStyle(TableStyle(ts))
    story += [Paragraph("At a glance", st["h"]), tbl, Spacer(1, 6)]

    story.append(Paragraph("What happened", st["h"]))
    for line_ in rep.narrative[:3]:
        story.append(B(line_))
    story += [Spacer(1, 4), _img(_chart_monthly(ctx, cur0), 172, 52)]

    story.append(Paragraph("Why it changed", st["h"]))
    for line_ in rep.narrative[3:7]:
        story.append(B(line_))
    ch = _chart_drivers(rep)
    if ch is not None:
        story += [Spacer(1, 3), _img(ch, 172, 44)]
    story.append(P("Contributions show where the change came from. They are not proof of cause.", "small"))

    story.append(Paragraph("What to expect next", st["h"]))
    if fc.can_forecast:
        story += [P(fc.summary()), _img(_chart_forecast(fc), 172, 58)]
        for w in fc.warnings[:3]:
            story.append(B(w))
    else:
        story.append(P(fc.summary()))

    story.append(PageBreak())
    story.append(Paragraph("Recommended actions", st["h"]))
    for r in recs:
        block = [Paragraph(escape(f"{r.title}"), st["rt"]), P(r.what_happened)]
        block += [B(e) for e in r.evidence[:3]]
        block += [P("What to check: " + " ".join(r.next_steps[:2]), "p"), P(f"Confidence: {r.confidence}. {r.confidence_reason}", "small")]
        story.append(KeepTogether(block))

    story.append(Paragraph("Data quality", st["h"]))
    raw, now = ctx.profile("raw"), ctx.profile("current")
    if raw is not None:
        story.append(P(f"The uploaded file scored {raw.health['score']}/100 for data health and {now.health['score']}/100 after approved cleaning. "
                       f"{len(ctx.session.applied)} cleaning step(s) were applied; the original file was not changed."))
        for i in raw.issues[:4]:
            story.append(B(f"{i['title']}: {i['rows']:,} rows. {i['impact']}"))
    else:
        story.append(P("No cleaning information is available for this dataset."))

    story.append(Paragraph("Definitions and method", st["h"]))
    for k in keys:
        story.append(B(f"{METRICS[k].label}: {METRICS[k].definition}"))
    story.append(B("Comparisons use the same number of days in each period. Forecasts are backtested on past data against a simple baseline; "
                   "ranges are calibrated on past forecast errors. Promotions, price changes, holidays and stock-outs are not modelled."))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(F, 7.5)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(18 * mm, 10 * mm, f"InsightFlow · generated {datetime.now():%d %b %Y} · figures are computed from the uploaded data")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                      title=f"{name} – {cur0.label}", author="InsightFlow").build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


# ----------------------------------------------------------------------------------------- Excel
def build_excel(ctx, period: Period | None = None, business_name: str | None = None) -> bytes:
    from openpyxl import Workbook
    from openpyxl.chart import LineChart, Reference
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    eng, name = ctx.engine, business_name or ctx.business_name
    cur0 = period or ctx.last_month()
    cur, base = like_for_like(cur0, eng.as_of)
    wb = Workbook()
    HDR = PatternFill("solid", fgColor="0B6E6E")
    thin = Side(style="thin", color="D8D3C6")

    def put(ws, df: pd.DataFrame, r0: int, formats: dict | None = None, widths: dict | None = None):
        formats = formats or {}
        for j, c in enumerate(df.columns, start=1):
            cell = ws.cell(r0, j, str(c))
            cell.font, cell.fill = Font(name="Arial", bold=True, color="FFFFFF", size=10), HDR
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for i, row in enumerate(df.itertuples(index=False), start=r0 + 1):
            for j, v in enumerate(row, start=1):
                if isinstance(v, pd.Timestamp):
                    v = v.to_pydatetime()
                elif isinstance(v, (np.floating, np.integer)):
                    v = None if pd.isna(v) else v.item()
                elif v is pd.NaT or (isinstance(v, float) and np.isnan(v)):
                    v = None
                cell = ws.cell(i, j, v)
                cell.font, cell.border = Font(name="Arial", size=10), Border(bottom=thin)
                f = formats.get(df.columns[j - 1])
                if f:
                    cell.number_format = f
        for j, c in enumerate(df.columns, start=1):
            w = (widths or {}).get(c) or min(max(len(str(c)) + 4, int(df[c].astype(str).str.len().quantile(0.9)) + 3 if len(df) else 10), 46)
            ws.column_dimensions[get_column_letter(j)].width = max(10, w)
        ws.freeze_panes = ws.cell(r0 + 1, 1)

    def title(ws, text, sub=None):
        ws["A1"], ws["A1"].font = text, Font(name="Arial", bold=True, size=14, color="1B2430")
        if sub:
            ws["A2"], ws["A2"].font = sub, Font(name="Arial", size=9, italic=True, color="5B6675")
        ws.sheet_view.showGridLines = False

    MONEY, INT, PCT = '"₹"#,##0;[Red]-"₹"#,##0', "#,##0", '0.0"%"'
    ws = wb.active
    ws.title = "Summary"
    title(ws, f"{name} – business summary", f"{cur.label} compared with {base.label}. Data through {eng.as_of:%d %b %Y}. Static snapshot generated by InsightFlow.")
    keys = [k for k in METRICS if k in eng.available_metrics()]
    kc, kb = eng.kpis(cur, keys), eng.kpis(base, keys)
    summ = pd.DataFrame([{"Measure": METRICS[k].label, cur.label: kc[k], base.label: kb[k],
                          "Change %": (kc[k] - kb[k]) if METRICS[k].kind == "pct" and kc[k] is not None and kb[k] is not None else change_pct(kc[k], kb[k]),
                          "Definition": METRICS[k].definition} for k in keys])
    put(ws, summ, 4, widths={"Measure": 24, cur.label: 18, base.label: 18, "Change %": 12, "Definition": 90})
    for i, k in enumerate(keys, start=5):
        f = {"money": MONEY, "int": INT, "pct": PCT}[METRICS[k].kind]
        ws.cell(i, 2).number_format = ws.cell(i, 3).number_format = f
        ws.cell(i, 4).number_format = '0.0"%"'
        ws.cell(i, 5).alignment = Alignment(wrap_text=True)
    n = 5 + len(keys) + 1
    ws.cell(n, 1, "Note: for percentage measures the change is in percentage points.").font = Font(name="Arial", size=9, italic=True, color="5B6675")

    wm = wb.create_sheet("Monthly")
    title(wm, "Monthly trend", "Complete months only.")
    cols = {k: eng.breakdown(k, by="month")[0].set_index("month")[k] for k in ("revenue", "orders", "profit", "margin_pct") if k in eng.available_metrics()}
    m = pd.DataFrame(cols).reset_index().rename(columns={"month": "Month", "revenue": "Revenue", "orders": "Orders", "profit": "Gross profit", "margin_pct": "Margin %"})
    put(wm, m.tail(36), 4, {"Month": "mmm yyyy", "Revenue": MONEY, "Orders": INT, "Gross profit": MONEY, "Margin %": '0.0"%"'})
    if len(m):
        ch = LineChart()
        ch.title, ch.style, ch.height, ch.width = "Revenue by month", 2, 8, 20
        n_rows = min(len(m), 36)
        ch.add_data(Reference(wm, min_col=2, min_row=4, max_row=4 + n_rows), titles_from_data=True)
        ch.set_categories(Reference(wm, min_col=1, min_row=5, max_row=4 + n_rows))
        ch.legend = None
        ch.roundedCorners = False
        ch.x_axis.delete, ch.y_axis.delete = False, False
        ch.y_axis.number_format = '#,##0'
        wm.add_chart(ch, "H4")

    rep = ctx.drivers("revenue", cur, base)
    wd = wb.create_sheet("Drivers")
    title(wd, f"What changed revenue: {base.label} → {cur.label}", " ".join(rep.narrative[:2]))
    r = 4
    for dim, t in rep.contributions.items():
        wd.cell(r, 1, f"By {dim}").font = Font(name="Arial", bold=True, size=11, color="0B6E6E")
        tt = t.rename(columns={dim: dim.title(), "base": base.label, "current": cur.label, "delta": "Change", "pct_change": "Change %", "share_of_change": "Share of net change %"})
        put(wd, tt, r + 1, {base.label: MONEY, cur.label: MONEY, "Change": MONEY, "Change %": '0.0"%"', "Share of net change %": '0.0"%"'})
        wd.freeze_panes = None
        r += len(tt) + 4
    if rep.pvm:
        wd.cell(r, 1, "Price / volume / mix").font = Font(name="Arial", bold=True, size=11, color="0B6E6E")
        put(wd, pd.DataFrame([{"Price & discount effect": rep.pvm["price"], "Volume": rep.pvm["volume"], "Mix": rep.pvm["mix"],
                               "New / lost products": rep.pvm["new_lost"], "Total": rep.pvm["total"]}]), r + 1, {c: MONEY for c in ["Price & discount effect", "Volume", "Mix", "New / lost products", "Total"]})
        wd.freeze_panes = None

    fc = ctx.forecast("revenue", "D", 30)
    wf = wb.create_sheet("Forecast")
    title(wf, "30-day revenue forecast", fc.summary())
    if fc.can_forecast:
        put(wf, fc.table.rename(columns={"date": "Date", "yhat": "Forecast", "lo80": "Low (80%)", "hi80": "High (80%)", "lo95": "Low (95%)", "hi95": "High (95%)"}), 4,
            {"Date": "dd mmm yyyy", **{c: MONEY for c in ["Forecast", "Low (80%)", "High (80%)", "Low (95%)", "High (95%)"]}})
        wf.cell(4, 8, "Backtest (past forecasts on unseen data)").font = Font(name="Arial", bold=True, size=10)
        lb = fc.leaderboard.rename(columns={"model": "Model", "mase": "MASE", "wape": "WAPE %", "mae": "MAE", "rmse": "RMSE", "bias": "Bias %", "vs_baseline_pct": "Better than baseline %"})
        for j, c in enumerate(lb.columns, start=8):
            cell = wf.cell(5, j, c)
            cell.font, cell.fill = Font(name="Arial", bold=True, color="FFFFFF", size=10), HDR
        for i, row in enumerate(lb.itertuples(index=False), start=6):
            for j, v in enumerate(row, start=8):
                wf.cell(i, j, None if (isinstance(v, float) and np.isnan(v)) else (round(v, 2) if isinstance(v, float) else v)).font = Font(name="Arial", size=10)
        for j in range(8, 15):
            wf.column_dimensions[get_column_letter(j)].width = 18

    wa = wb.create_sheet("Anomalies & gaps")
    title(wa, "Unusual days and unexplained sales gaps")
    an, so = ctx.anomalies(), ctx.stockouts()
    put(wa, an.rename(columns={"date": "Date", "actual": "Actual", "expected": "Normal", "deviation_pct": "Deviation %", "score": "Score", "kind": "Type"}), 3,
        {"Date": "dd mmm yyyy", "Actual": MONEY, "Normal": MONEY, "Deviation %": '0.0"%"', "Score": "0.0"})
    if len(so):
        r0 = 5 + len(an)
        wa.cell(r0, 1, "Products that stopped selling").font = Font(name="Arial", bold=True, size=11, color="0B6E6E")
        put(wa, so.rename(columns={"product": "Product", "start": "From", "end": "To", "days": "Days", "prior_sell_rate": "Normally sells on % of days", "est_lost_revenue": "Est. missed revenue", "ongoing": "Ongoing"}),
            r0 + 1, {"From": "dd mmm yyyy", "To": "dd mmm yyyy", "Normally sells on % of days": '0"%"', "Est. missed revenue": MONEY})
        wa.freeze_panes = None

    if eng.has("customer_id"):
        wc = wb.create_sheet("Customers")
        title(wc, "Customer segments and win-back list")
        _, seg = ctx.rfm()
        put(wc, seg.rename(columns={"segment": "Segment", "customers": "Customers", "revenue": "Revenue", "avg_orders": "Avg orders", "avg_days_since_last": "Avg days since last order",
                                    "share_of_customers": "% of customers", "share_of_revenue": "% of revenue"}), 3,
            {"Revenue": MONEY, "Customers": INT, "Avg orders": "0.0", "Avg days since last order": "0", "% of customers": '0.0"%"', "% of revenue": '0.0"%"'})
        wb_ = ctx.winback().head(200)
        r0 = 6 + len(seg)
        wc.cell(r0, 1, "Customers overdue to reorder (top 200 by lifetime revenue)").font = Font(name="Arial", bold=True, size=11, color="0B6E6E")
        put(wc, wb_.rename(columns={"customer_id": "Customer", "orders": "Orders", "revenue": "Lifetime revenue", "last_order": "Last order", "typical_gap_days": "Usual gap (days)",
                                    "days_since_last": "Days since last order", "overdue_x": "Times overdue"}), r0 + 1,
            {"Lifetime revenue": MONEY, "Last order": "dd mmm yyyy", "Usual gap (days)": "0", "Times overdue": "0.0"})
        wc.freeze_panes = None

    if ctx.session is not None:
        wl = wb.create_sheet("Cleaning log")
        title(wl, "Data cleaning audit trail", "Every change applied to your file. The original upload was never modified.")
        put(wl, ctx.session.log_df().rename(columns={"step": "Step", "title": "What was done", "rows_before": "Rows before", "rows_after": "Rows after", "rows_changed": "Rows affected", "detail": "Detail"}),
            3, {"Rows before": INT, "Rows after": INT, "Rows affected": INT}, {"What was done": 60, "Detail": 70})
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def _md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def data_quality_markdown(ctx) -> str:
    raw, now = ctx.profile("raw"), ctx.profile("current")
    if raw is None:
        return "No cleaning information is available."
    lines = ["# Data quality report", "", f"- Health score as uploaded: **{raw.health['score']}/100**",
             f"- Health score after cleaning: **{now.health['score']}/100**", "", "## How the score is calculated", "",
             _md_table(raw.health["components"]), "", "## Issues found in the uploaded file", ""]
    for i in raw.issues:
        lines.append(f"- **{i['title']}** ({i['severity']}, {i['rows']:,} rows): {i['detail']} *Impact:* {i['impact']}")
    return "\n".join(lines) + "\n\n" + ctx.session.report_markdown()
