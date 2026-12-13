from datetime import date

import numpy as np
import pandas as pd

from insightflow.ingest import IngestError, load_file
from insightflow.parsing import fuzzy_merge_candidates, parse_dates, parse_number, standardise_text
from insightflow.periods import like_for_like, parse_periods
from insightflow.schema import detect_mapping

import pytest

AS_OF = date(2026, 10, 31)


def test_parse_number_messy_formats():
    out = parse_number(pd.Series(["₹1,299.00", "Rs. 2,499", "1,43,920.50", "(250)", "1299/-", "abc", None, 12, "5-"]))
    np.testing.assert_allclose(out.to_numpy(), [1299, 2499, 143920.5, -250, 1299, np.nan, np.nan, 12, -5], equal_nan=True)


def test_parse_dates_mixed_formats_and_ambiguity():
    d, info = parse_dates(pd.Series(["2026-10-07", "07/10/2026", "13/10/2026", "7-Oct-26", None, "garbage"]))
    assert d.iloc[:4].tolist() == [pd.Timestamp("2026-10-07"), pd.Timestamp("2026-10-07"), pd.Timestamp("2026-10-13"), pd.Timestamp("2026-10-07")]
    assert pd.isna(d.iloc[4]) and pd.isna(d.iloc[5]) and info["unparsed"] == 1 and info["dayfirst"] is True
    _, amb = parse_dates(pd.Series(["05/04/2026", "06/04/2026"]))
    assert amb["ambiguous"] is True


def test_standardise_and_fuzzy():
    out, mp = standardise_text(pd.Series(["Wireless Earbuds Pro"] * 5 + ["wireless earbuds pro", " WIRELESS EARBUDS PRO ", None]))
    assert set(out.dropna()) == {"Wireless Earbuds Pro"} and len(mp) == 2
    s = pd.Series(["Wireless Earbuds Pro"] * 200 + ["Wireles Earbuds Pro"] * 3 + ["Yoga Mat 6mm"] * 100)
    assert fuzzy_merge_candidates(s) == {"Wireles Earbuds Pro": "Wireless Earbuds Pro"}
    assert fuzzy_merge_candidates(pd.Series(["Steel Bottle 1L"] * 50 + ["Steel Bottle 2L"] * 50)) == {}   # two real products are never merged


def test_period_phrases_are_data_relative_and_explained():
    p = parse_periods("Why did sales decrease last month?", AS_OF)[0]
    assert p.label == "October 2026" and "latest complete month" in p.note
    a, b = parse_periods("compare this quarter with previous quarter", AS_OF)
    assert (a.label, b.label) == ("Q4 2026", "Q3 2026")
    assert parse_periods("what may happen", AS_OF) == []                  # 'may' the verb is not May
    assert parse_periods("revenue in may 2026", AS_OF)[0].label == "May 2026"
    assert parse_periods("sales in March", AS_OF)[0].label == "March 2026"
    cur, base = like_for_like(a, AS_OF)
    assert cur.days == 31 and base.days == 31 and "first 31 days" in base.label     # partial quarter is compared like-for-like


def test_mapping_detects_indian_export_headers(bundle):
    m = detect_mapping(bundle.messy)
    assert m.fields["date"] == "Invoice Date" and m.fields["revenue"] == "Amount" and m.fields["customer_id"] == "Party Name"
    assert m.fields["cost"] == "Total Cost (COGS)" and m.fields["order_id"] == "Invoice No" and not m.problems()


def test_ingest_delimiters_encodings_limits(tmp_path):
    raw = "Date;Amount;Item\n2026-01-01;100;A\n2026-01-02;200;B\n".encode("utf-8-sig")
    df, notes = load_file(raw, "x.csv")
    assert list(df.columns) == ["Date", "Amount", "Item"] and any("delimiter" in n for n in notes)
    with pytest.raises(IngestError):
        load_file(b"a,b\n1,2\n", "x.exe")
    xl = tmp_path / "t.xlsx"
    pd.DataFrame({"Date": pd.to_datetime(["2026-01-01"]), "Amount": [5.0], "Item": ["A"]}).to_excel(xl, index=False)
    df2, _ = load_file(xl)
    assert len(df2) == 1
