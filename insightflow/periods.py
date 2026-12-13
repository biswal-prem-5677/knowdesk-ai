"""Calendar periods and natural-language period parsing.

"Today" for an uploaded file is the last date in the data (`as_of`). "Last month" means the latest
*complete* month in the data, which is what a monthly business review normally wants. Every relative
phrase is returned with a note saying how it was interpreted, so the answer can state it.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, replace
from datetime import date, timedelta

MONTHS: dict[str, int] = {}
for _i in range(1, 13):
    MONTHS[calendar.month_name[_i].lower()] = _i
    MONTHS[calendar.month_abbr[_i].lower()] = _i
MONTHS["sept"] = 9


@dataclass(frozen=True)
class Period:
    start: date
    end: date
    label: str
    kind: str = "range"  # month | quarter | year | week | days | range
    note: str | None = None

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    def sql(self, col: str = "date") -> str:
        return f"{col} BETWEEN DATE '{self.start.isoformat()}' AND DATE '{self.end.isoformat()}'"

    def with_note(self, note: str | None) -> "Period":
        return replace(self, note=note)

    def clip(self, lo: date, hi: date) -> "Period | None":
        s, e = max(self.start, lo), min(self.end, hi)
        if s > e:
            return None
        if (s, e) == (self.start, self.end):
            return self
        return replace(self, start=s, end=e)


def _month_end(y: int, m: int) -> date:
    return date(y, m, calendar.monthrange(y, m)[1])


def month_period(y: int, m: int) -> Period:
    return Period(date(y, m, 1), _month_end(y, m), f"{calendar.month_name[m]} {y}", "month")


def quarter_period(y: int, q: int) -> Period:
    m0 = 3 * (q - 1) + 1
    return Period(date(y, m0, 1), _month_end(y, m0 + 2), f"Q{q} {y}", "quarter")


def year_period(y: int) -> Period:
    return Period(date(y, 1, 1), date(y, 12, 31), str(y), "year")


def week_period(d: date) -> Period:
    start = d - timedelta(days=d.weekday())
    return Period(start, start + timedelta(days=6), f"week of {start:%d %b %Y}", "week")


def days_period(end: date, n: int) -> Period:
    return Period(end - timedelta(days=n - 1), end, f"last {n} days", "days")


def containing(kind: str, d: date) -> Period:
    if kind == "month":
        return month_period(d.year, d.month)
    if kind == "quarter":
        return quarter_period(d.year, (d.month - 1) // 3 + 1)
    if kind == "year":
        return year_period(d.year)
    if kind == "week":
        return week_period(d)
    raise ValueError(f"unknown period kind: {kind}")


def previous_period(p: Period) -> Period:
    if p.kind in ("month", "quarter", "year", "week"):
        return containing(p.kind, p.start - timedelta(days=1))
    n = p.days
    end = p.start - timedelta(days=1)
    start = end - timedelta(days=n - 1)
    return Period(start, end, f"{start:%d %b} – {end:%d %b %Y}", "range")


def same_period_last_year(p: Period) -> Period:
    try:
        s, e = p.start.replace(year=p.start.year - 1), p.end.replace(year=p.end.year - 1)
    except ValueError:
        s, e = p.start - timedelta(days=365), p.end - timedelta(days=365)
    return Period(s, e, f"{p.label} (previous year)", "range")


def last_complete(kind: str, data_max: date) -> Period:
    cur = containing(kind, data_max)
    return cur if data_max >= cur.end else previous_period(cur)


def like_for_like(cur: Period, data_max: date) -> tuple[Period, Period]:
    """Return (current clipped to data, previous period of equal elapsed length)."""
    clipped = cur.clip(date(1900, 1, 1), data_max) or cur
    base = previous_period(cur)
    if clipped.end < cur.end:  # partial period: compare the same number of elapsed days
        n = clipped.days
        base = replace(base, end=min(base.end, base.start + timedelta(days=n - 1)),
                       label=f"{base.label} (first {n} days)")
        clipped = replace(clipped, label=f"{cur.label} (to {clipped.end:%d %b})")
    return clipped, base


def _shift_month(y: int, m: int, k: int) -> tuple[int, int]:
    idx = y * 12 + (m - 1) + k
    return idx // 12, idx % 12 + 1


_MON = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
        r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_PAT = [
    ("lastn", re.compile(r"\b(?:last|past|previous|prior)\s+(\d{1,3})\s+(day|week|month)s?\b", re.I)),
    ("rel", re.compile(r"\b(last|previous|prior|this|current|latest)\s+(week|month|quarter|year)\b", re.I)),
    ("ytd", re.compile(r"\b(ytd|year[\s-]*to[\s-]*date)\b", re.I)),
    ("qnum", re.compile(r"\bq([1-4])\b(?:[\s,'-]*(20\d\d))?", re.I)),
    ("qword", re.compile(r"\b(first|second|third|fourth)\s+quarter\b(?:\s+(?:of\s+)?(20\d\d))?", re.I)),
    ("month", re.compile(rf"\b({_MON})\b\.?(?:[\s,'-]*(20\d\d)\b)?", re.I)),
    ("year", re.compile(r"\b(20\d\d)\b")),
]
_MAY_OK = re.compile(r"\b(?:in|of|for|during|from|to|vs|versus|and|between|than|with|against|since|until)\s+$", re.I)
_QWORD = {"first": 1, "second": 2, "third": 3, "fourth": 4}


def parse_periods(text: str, as_of: date) -> list[Period]:
    """Extract periods mentioned in `text`, in order of appearance."""
    t = text or ""
    cands = []
    for kind, rx in _PAT:
        for m in rx.finditer(t):
            cands.append((m.start(), m.end(), kind, m))
    cands.sort(key=lambda c: (c[0], -(c[1] - c[0])))
    chosen, last_end = [], -1
    for s, e, kind, m in cands:
        if s < last_end:
            continue
        if kind == "month" and m.group(1).lower() == "may" and not m.group(2) and not _MAY_OK.search(t[:s]):
            continue
        chosen.append((kind, m))
        last_end = e
    out: list[Period] = []
    for kind, m in chosen:
        p = _resolve(kind, m, as_of, out)
        if p is not None:
            out.append(p)
    return out


def _recent(y_builder, as_of: date):
    y = as_of.year
    p = y_builder(y)
    if p.start > as_of:
        p = y_builder(y - 1)
    return p


def _resolve(kind: str, m: re.Match, as_of: date, prior: list[Period]) -> Period | None:
    if kind == "lastn":
        n, unit = int(m.group(1)), m.group(2).lower()
        if unit == "day":
            return days_period(as_of, n)
        if unit == "week":
            end = last_complete("week", as_of).end
            return Period(end - timedelta(days=7 * n - 1), end, f"last {n} weeks", "range")
        end_p = last_complete("month", as_of)
        y, mo = _shift_month(end_p.start.year, end_p.start.month, -(n - 1))
        return Period(date(y, mo, 1), end_p.end, f"last {n} months ({calendar.month_abbr[mo]} {y} – {end_p.label})", "range")
    if kind == "rel":
        word, unit = m.group(1).lower(), m.group(2).lower()
        if word in ("this", "current"):
            p = containing(unit, as_of)
            if as_of < p.end:
                p = p.with_note(f"{p.label} is incomplete: the data ends {as_of:%d %b %Y}.")
            return p
        if word in ("previous", "prior") and prior and prior[-1].kind == unit:
            return previous_period(prior[-1])
        p = last_complete(unit, as_of)
        return p.with_note(f"'{m.group(0)}' was read as {p.label}, the latest complete {unit} in your data "
                           f"(data ends {as_of:%d %b %Y}).")
    if kind == "ytd":
        return Period(date(as_of.year, 1, 1), as_of, f"{as_of.year} year to date", "range")
    if kind in ("qnum", "qword"):
        q = int(m.group(1)[0:1]) if kind == "qnum" else _QWORD[m.group(1).lower()]
        yr = m.group(2)
        if yr:
            return quarter_period(int(yr), q)
        return _recent(lambda y: quarter_period(y, q), as_of)
    if kind == "month":
        mo = MONTHS[m.group(1).lower().rstrip(".")]
        if m.group(2):
            return month_period(int(m.group(2)), mo)
        return _recent(lambda y: month_period(y, mo), as_of)
    if kind == "year":
        y = int(m.group(1))
        return year_period(y) if y <= as_of.year else None
    return None
