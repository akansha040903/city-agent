"""
Offline tests: we replace the real API with fake data, so no internet is needed.
Run:  python -m pytest -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

import tools


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path / "cache")  # fresh cache each test
    tools.reset_state()


def fake_rows(n=200):
    return [
        {"created_date": f"2024-{(i % 12) + 1:02d}-15T10:00:00.000", "borough": "BROOKLYN" if i % 2 else "QUEENS"}
        for i in range(n)
    ]


def patch_api(monkeypatch, payload):
    class FakeResp:
        def raise_for_status(self): pass
        def json(self): return payload
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: FakeResp())


def test_search_catalog(monkeypatch):
    patch_api(monkeypatch, {"results": [{"resource": {"id": "abcd-1234", "name": "Noise", "description": "d"}}]})
    assert "abcd-1234" in tools.search_catalog("noise")


def test_inspect_columns(monkeypatch):
    patch_api(monkeypatch, {"columns": [{"fieldName": "borough", "dataTypeName": "text"}]})
    assert "borough (text)" in tools.inspect_columns("abcd-1234")


def test_query_and_sql(monkeypatch):
    patch_api(monkeypatch, fake_rows())
    assert "200 rows loaded" in tools.query_soda("abcd-1234", "created_date, borough")
    out = tools.run_sql("SELECT borough, COUNT(*) AS n FROM data GROUP BY borough ORDER BY borough")
    assert "BROOKLYN" in out and "QUEENS" in out


def test_sql_without_data():
    assert "no data loaded" in tools.run_sql("SELECT 1")


def test_sql_error_is_returned_as_text(monkeypatch):
    patch_api(monkeypatch, fake_rows())
    tools.query_soda("abcd-1234", "created_date, borough")
    assert tools.run_sql("SELECT nope FROM data").startswith("ERROR")


def test_validate_pass(monkeypatch):
    patch_api(monkeypatch, fake_rows())
    tools.query_soda("abcd-1234", "created_date, borough")
    assert tools.validate_data("created_date", "2024-01-01", "2024-12-31").startswith("PASS")


def test_validate_fails_on_missing_column(monkeypatch):
    patch_api(monkeypatch, fake_rows())
    tools.query_soda("abcd-1234", "created_date, borough")
    assert "not in the loaded data" in tools.validate_data("neighborhood", "2024-01-01", "2024-12-31")


def test_validate_fails_on_too_few_rows(monkeypatch):
    patch_api(monkeypatch, fake_rows(10))
    tools.query_soda("abcd-1234", "created_date, borough")
    assert "only 10 rows" in tools.validate_data("created_date", "2024-01-01", "2024-12-31")


def test_validate_fails_on_short_date_range(monkeypatch):
    rows = [{"created_date": "2024-01-10T00:00:00", "borough": "X"}] * 200
    patch_api(monkeypatch, rows)
    tools.query_soda("abcd-1234", "created_date, borough")
    assert "ends 2024-01-10" in tools.validate_data("created_date", "2024-01-01", "2024-12-31")


def test_empty_result_message(monkeypatch):
    patch_api(monkeypatch, [])
    assert "0 rows returned" in tools.query_soda("abcd-1234", "x")


def test_step_log_records_every_call(monkeypatch):
    patch_api(monkeypatch, fake_rows())
    tools.query_soda("abcd-1234", "created_date, borough")
    tools.validate_data("created_date", "2024-01-01", "2024-12-31")
    assert [s["tool"] for s in tools.STEP_LOG] == ["query_soda", "validate_data"]


def test_cache_avoids_second_call(monkeypatch):
    calls = []
    class FakeResp:
        def raise_for_status(self): pass
        def json(self): return {"results": []}
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: calls.append(1) or FakeResp())
    tools.search_catalog("noise")
    tools.search_catalog("noise")
    assert len(calls) == 1


def test_broken_ui_hook_does_not_break_tools():
    """Streamlit cannot draw from CrewAI's threads; a failing hook must not make the tool fail."""
    def bad_hook(step):
        raise RuntimeError("")
    tools.reset_state()
    tools.STEP_HOOK = bad_hook
    try:
        tools.log_step("x", {}, "ok")
    finally:
        tools.STEP_HOOK = None
    assert tools.STEP_LOG[-1]["result"] == "ok"


def test_validate_uses_first_and_last_date_columns():
    import polars as pl
    tools.reset_state()
    tools.STATE["df"] = pl.DataFrame({"borough": ["BRONX", "QUEENS", "BROOKLYN"], "n": ["5", "6", "7"],
                                      "first_date": ["2025-01-01T00:01:00.000"] * 3,
                                      "last_date": ["2025-12-31T23:59:00.000"] * 3})
    assert tools.validate_data("first_date", "2025-01-01", "2025-12-31", 3).startswith("PASS")
    assert tools.validate_data("first_date", "2024-01-01", "2025-12-31", 3).startswith("FAIL")
