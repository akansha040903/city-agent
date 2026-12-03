"""
Tests the retry loop in agents.run_question WITHOUT any LLM: we swap build_crew
for a fake crew that returns scripted answers and logs scripted tool results.
Run:  python -m pytest -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

import agents
import tools


class FakeCrew:
    def __init__(self, script):
        self.script = script          # list of (dataset_id, validation_result, final_text)
    def kickoff(self):
        dataset, validation, text = self.script.pop(0)
        tools.STATE["dataset_id"] = dataset
        if validation:
            tools.log_step("validate_data", {}, validation)
        return text


def use_script(monkeypatch, script):
    monkeypatch.setattr(agents, "build_crew", lambda q, excluded: FakeCrew(script))


def test_first_attempt_ok(monkeypatch):
    use_script(monkeypatch, [("aaaa-1111", "PASS: 500 rows", "ANSWER: Brooklyn had the most.")])
    r = agents.run_question("q")
    assert r["status"] == "ok" and r["attempts"] == 1 and "Brooklyn" in r["answer"]


def test_retry_after_failed_validation(monkeypatch):
    use_script(monkeypatch, [
        ("aaaa-1111", "FAIL: only 3 rows", "RETRY: too few rows"),
        ("bbbb-2222", "PASS: 900 rows", "ANSWER: Queens."),
    ])
    r = agents.run_question("q")
    assert r["status"] == "ok" and r["attempts"] == 2
    assert [s["tool"] for s in r["steps"]].count("retry") == 1


def test_answer_without_passing_check_is_rejected(monkeypatch):
    use_script(monkeypatch, [
        ("aaaa-1111", None, "ANSWER: made up"),                 # never validated
        ("bbbb-2222", "FAIL: data ends too early", "ANSWER: also made up"),
        ("cccc-3333", "PASS: 800 rows", "ANSWER: real answer"),
    ])
    r = agents.run_question("q")
    assert r["status"] == "ok" and r["attempts"] == 3 and r["answer"] == "real answer"


def test_gives_up_after_max_attempts(monkeypatch):
    use_script(monkeypatch, [(f"d{i}", "FAIL: x", "RETRY: no") for i in range(agents.MAX_ATTEMPTS)])
    r = agents.run_question("q")
    assert r["status"] == "failed" and r["attempts"] == agents.MAX_ATTEMPTS


def test_llm_error_is_reported_not_raised(monkeypatch):
    class Boom:
        def kickoff(self): raise RuntimeError("rate limit")
    monkeypatch.setattr(agents, "build_crew", lambda q, excluded: Boom())
    r = agents.run_question("q")
    assert r["status"] == "error" and "rate limit" in r["answer"]


# ---- rate limits and overloaded providers ----------------------------------
class PassingCrew:
    """Pretends to be a crew whose answer passes validation."""
    def kickoff(self):
        tools.STATE["dataset_id"] = "aaaa-1111"
        tools.log_step("validate_data", {}, "PASS: 500 rows")
        return "ANSWER: fine"


def test_waits_the_time_google_asks_for_then_retries(monkeypatch):
    waits = []
    monkeypatch.setattr(agents, "SLEEP", lambda s: waits.append(s))
    monkeypatch.setattr(agents, "MODELS", ["m1"])
    calls = []

    class Flaky:
        def kickoff(self):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 23.1s.")
            return PassingCrew().kickoff()

    monkeypatch.setattr(agents, "build_crew", lambda q, excluded: Flaky())
    r = agents.run_question("q")
    assert r["status"] == "ok" and r["attempts"] == 1   # the retry did not use up a dataset attempt
    assert waits == [25]                                # 23 s asked for + 2 s margin
    assert "wait" in [s["tool"] for s in r["steps"]]


def test_switches_to_next_model_when_overloaded(monkeypatch):
    monkeypatch.setattr(agents, "SLEEP", lambda s: None)
    monkeypatch.setattr(agents, "MODELS", ["m1", "m2"])
    used = []

    class Crew:
        def kickoff(self):
            used.append(agents.current_model())
            if agents.current_model() == "m1":
                raise RuntimeError("503 UNAVAILABLE: high demand")
            return PassingCrew().kickoff()

    monkeypatch.setattr(agents, "build_crew", lambda q, excluded: Crew())
    r = agents.run_question("q")
    assert r["status"] == "ok" and used == ["m1", "m2"]
    assert "switch_model" in [s["tool"] for s in r["steps"]]


def test_gives_up_after_too_many_transient_errors(monkeypatch):
    monkeypatch.setattr(agents, "SLEEP", lambda s: None)
    monkeypatch.setattr(agents, "MODELS", ["m1"])
    calls = []

    class Always429:
        def kickoff(self):
            calls.append(1)
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(agents, "build_crew", lambda q, excluded: Always429())
    r = agents.run_question("q")
    assert r["status"] == "error" and len(calls) == agents.MAX_TRANSIENT_RETRIES + 1


def test_error_classification():
    assert agents.is_transient(RuntimeError("503 UNAVAILABLE"))
    assert not agents.is_transient(RuntimeError("invalid API key"))
    assert agents.seconds_to_wait(RuntimeError("{'retryDelay': '23s'}")) == 25
    assert agents.seconds_to_wait(RuntimeError("no hint here")) == 30


# ---- the finder must load data (enforced in code) ----------------------------
def test_finder_is_sent_back_until_data_is_loaded(monkeypatch):
    calls = {"finder": 0}

    class FakeFinder:
        def kickoff(self):
            calls["finder"] += 1
            if calls["finder"] == 2:                      # only the 2nd try loads data
                import polars as pl
                tools.STATE["df"] = pl.DataFrame({"month": ["2025-01-01"], "n": ["5"]})
            return "DATASET: x"

    class FakeAnalyst:
        def kickoff(self):
            tools.log_step("validate_data", {}, "PASS: 12 rows")
            return "ANSWER: ok"

    monkeypatch.setattr(agents, "finder_crew", lambda q, ex, nudge="": (FakeFinder(), None))
    monkeypatch.setattr(agents, "analyst_crew", lambda q, found: FakeAnalyst())
    tools.reset_state()
    assert agents.Attempt("q", []).kickoff() == "ANSWER: ok"
    assert calls["finder"] == 2
    assert [s["tool"] for s in tools.STEP_LOG].count("finder_stopped_early") == 1


def test_finder_that_never_loads_data_gives_retry(monkeypatch):
    class Lazy:
        def kickoff(self): return "DATASET: x"
    monkeypatch.setattr(agents, "finder_crew", lambda q, ex, nudge="": (Lazy(), None))
    monkeypatch.setattr(agents, "load_data_directly", lambda q, found: False)
    tools.reset_state()
    assert agents.Attempt("q", []).kickoff().startswith("RETRY:")


def test_fallback_loader_runs_the_models_query(monkeypatch):
    class FakeLLM:
        def call(self, prompt):
            return 'Sure: {"select": "date_trunc_ym(created_date) as month, borough, count(*) as n", "where": "x", "group": "month, borough"}'
    seen = {}
    def fake_query(dataset_id, select, where="", limit=5000, group=""):
        import polars as pl
        seen.update(dataset_id=dataset_id, group=group)
        tools.STATE["df"] = pl.DataFrame({"month": ["2025-01-01"], "borough": ["X"], "n": ["3"]})
        return "1 rows loaded"
    monkeypatch.setattr(agents, "make_llm", lambda: FakeLLM())
    monkeypatch.setattr(tools, "query_soda", fake_query)
    tools.reset_state()
    assert agents.load_data_directly("q", "DATASET: erm2-nwe9 | ...") is True
    assert seen == {"dataset_id": "erm2-nwe9", "group": "month, borough"}


def test_sql_pasted_into_answer_is_removed(monkeypatch):
    use_script(monkeypatch, [("aaaa-1111", "PASS: 6 rows", "ANSWER: The Bronx had the most.\n\nSELECT borough FROM data}")])
    r = agents.run_question("q")
    assert r["answer"] == "The Bronx had the most."


def test_add_date_range_adds_missing_dates():
    s = agents.add_date_range("incident_zip, count(*) as n", "created_date >= '2025-01-01T00:00:00' and complaint_type like 'Rodent%'", "incident_zip")
    assert s.endswith("min(created_date) as first_date, max(created_date) as last_date")
    assert agents.add_date_range("date_trunc_ym(created_date) as month, count(*) as n", "created_date >= 'x'", "month").endswith("as n")
    assert agents.add_date_range("borough, count(*) as n", "", "borough") == "borough, count(*) as n"


def test_answer_for_too_short_period_is_retried_without_banning(monkeypatch):
    class OneMonthCrew:
        def kickoff(self):
            tools.STATE["dataset_id"] = "erm2-nwe9"
            tools.log_step("validate_data", {"expected_start": "2025-01-01", "expected_end": "2025-01-31"}, "PASS: 5 rows")
            return "ANSWER: January only"
    class FullYearCrew:
        def kickoff(self):
            tools.STATE["dataset_id"] = "erm2-nwe9"
            tools.log_step("validate_data", {"expected_start": "2025-01-01", "expected_end": "2025-12-31"}, "PASS: 5 rows")
            return "ANSWER: whole year"
    crews = [OneMonthCrew(), FullYearCrew()]
    seen_excluded = []
    def build(q, excluded):
        seen_excluded.append(list(excluded))
        return crews.pop(0)
    monkeypatch.setattr(agents, "build_crew", build)
    r = agents.run_question("Top 5 complaint types in Brooklyn in 2025?")
    assert r["status"] == "ok" and r["answer"] == "whole year" and r["attempts"] == 2
    assert seen_excluded[1] == []        # the right dataset was not banned
