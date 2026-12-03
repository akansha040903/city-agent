"""Offline tests for the evaluation scoring (no internet, no LLM)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import polars as pl

import eval as ev
import tools


def test_label_text_turns_months_into_names():
    assert ev.label_text("2025-01-01T00:00:00.000") == "january"
    assert ev.label_text("BRONX") == "bronx"
    assert ev.label_text("10035") == "10035"


def test_expected_answer_picks_the_biggest_count(monkeypatch):
    def fake_query(dataset_id, select, where="", limit=5000, group=""):
        tools.STATE["df"] = pl.DataFrame({"label": ["QUEENS", "BRONX", None], "n": ["5", "9", "99"]})
        return "3 rows loaded"
    monkeypatch.setattr(tools, "query_soda", fake_query)
    assert ev.expected_answer("borough", "x") == "BRONX"     # the null label is ignored


def test_passes_needs_ok_status_and_the_label():
    assert ev.passes({"status": "ok", "answer": "The Bronx had the most."}, "BRONX")
    assert not ev.passes({"status": "failed", "answer": "The Bronx"}, "BRONX")
    assert not ev.passes({"status": "ok", "answer": "Queens had the most."}, "BRONX")


def test_there_are_15_to_20_cases():
    assert 15 <= len(ev.CASES) <= 20
