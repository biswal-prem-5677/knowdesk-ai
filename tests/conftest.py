import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from insightflow.cleaning import CleaningSession  # noqa: E402
from insightflow.context import AnalysisContext  # noqa: E402
from insightflow.demo_data import make_demo  # noqa: E402
from insightflow.engine import Engine  # noqa: E402
from insightflow.schema import detect_mapping  # noqa: E402


@pytest.fixture(scope="session")
def bundle():
    return make_demo()


@pytest.fixture(scope="session")
def session(bundle):
    ses = CleaningSession(bundle.messy, detect_mapping(bundle.messy), today=date(2026, 12, 7))
    ses.approve_all()
    return ses


@pytest.fixture(scope="session")
def ctx(session, bundle):
    return AnalysisContext(Engine(session.canonical_frame()), session, "Test", bundle.stock)
