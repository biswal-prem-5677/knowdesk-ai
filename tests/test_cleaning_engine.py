import numpy as np
import pandas as pd
import pytest

from insightflow.cleaning import CleaningSession
from insightflow.engine import Engine
from insightflow.periods import month_period
from insightflow.schema import detect_mapping
from insightflow.sql_guard import SQLGuardError, validate_sql
from datetime import date


def test_original_is_never_modified_and_undo_is_exact(bundle):
    ses = CleaningSession(bundle.messy.copy(), detect_mapping(bundle.messy), today=date(2026, 12, 7))
    before = ses.raw.copy()
    n0 = len(ses.working)
    ses.apply([a.id for a in ses.plan() if a.default_on])
    assert len(ses.working) < n0 and ses.raw.equals(before)
    ses.undo()
    ses.reset()
    assert len(ses.working) == n0


def test_nothing_destructive_by_default(bundle):
    ses = CleaningSession(bundle.messy, detect_mapping(bundle.messy), today=date(2026, 12, 7))
    plan = {a.id: a for a in ses.plan()}
    assert plan["drop_duplicates"].default_on and plan["standardise_text"].default_on
    assert not plan["merge_similar_names"].default_on                      # fuzzy merges need review
    ses.apply([a.id for a in ses.plan() if a.default_on])
    ses.apply([a.id for a in ses.plan() if a.default_on])
    assert ses.working["_flag_outlier"].sum() == bundle.truth["n_outliers"]          # flagged...
    assert "drop_outliers" in {a.id for a in ses.plan()} and len(ses.working) > len(bundle.expected_clean)   # ...but not deleted


def test_full_cleaning_reproduces_ground_truth(session, bundle):
    w, e = session.canonical_frame(), bundle.expected_clean
    assert len(w) == len(e)
    assert w["revenue"].sum() == pytest.approx(e["revenue"].sum(), abs=0.01)
    assert w.groupby("product")["revenue"].sum().round(2).equals(e.groupby("product")["revenue"].sum().round(2))
    assert w.groupby("region")["revenue"].sum().round(2).equals(e.groupby("region")["revenue"].sum().round(2))
    assert (w["date"].min(), w["date"].max()) == (e["date"].min(), e["date"].max())
    assert (session.log_df()["rows_changed"].sum() > 0) and "not modified" in session.report_markdown()


def test_kpis_match_pandas(ctx, bundle):
    e = bundle.expected_clean
    x = e[(e["date"] >= "2026-10-01") & (e["date"] <= "2026-10-31")]
    k = ctx.engine.kpis(month_period(2026, 10))
    assert k["revenue"] == pytest.approx(x["revenue"].sum(), abs=0.01)
    assert k["orders"] == x.loc[x["revenue"] > 0, "order_id"].nunique()
    assert k["profit"] == pytest.approx((x["revenue"] - x["cost"]).sum(), abs=0.01)
    assert k["customers"] == x.loc[x["revenue"] > 0, "customer_id"].nunique()


@pytest.mark.parametrize("sql", ["SELECT product, SUM(revenue) FROM orders GROUP BY 1",
                                 "WITH m AS (SELECT date_trunc('month', date) d, SUM(revenue) r FROM orders GROUP BY 1) SELECT * FROM m"])
def test_sql_guard_allows_read_only_selects(ctx, sql):
    df, safe = ctx.engine.run_user_sql(sql)
    assert len(df) > 0 and "LIMIT" in safe.upper()


@pytest.mark.parametrize("sql", ["DROP TABLE orders", "SELECT * FROM read_csv('/etc/passwd')", "SELECT * FROM orders; DELETE FROM orders",
                                 "SELECT * FROM information_schema.tables", "ATTACH 'x.db'", "COPY orders TO 'x.csv'", "PRAGMA database_list",
                                 "SELECT * FROM secrets", "INSERT INTO orders VALUES (1)", "SELECT * FROM duckdb_tables()", "UPDATE orders SET revenue=0", ""])
def test_sql_guard_blocks_everything_else(sql):
    with pytest.raises(SQLGuardError):
        validate_sql(sql)


def test_engine_is_read_only_even_if_validator_were_bypassed(ctx):
    for stmt in ("DROP TABLE orders", "SELECT * FROM read_csv('/etc/passwd')", "SET enable_external_access=true"):
        with pytest.raises(Exception):
            ctx.engine.q(stmt)
    assert ctx.engine.kpis(month_period(2026, 10), ["revenue"])["revenue"] > 0


def test_runaway_query_is_interrupted(ctx):
    with pytest.raises(Exception):
        ctx.engine.q("SELECT COUNT(*) FROM orders a, orders b, orders c", timeout=1.0)
