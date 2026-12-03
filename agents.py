"""
agents.py - the two CrewAI agents and the retry loop.

Why this is an AGENT and not a pipeline:
  1. The LLM chooses which tool to call and when (we never hard-code the order).
  2. A loop driven by results: if validation fails or the dataset lacks a field,
     the run is retried with a DIFFERENT dataset.
  3. A check before finishing: validate_data must have returned PASS, or the
     answer is rejected (enforced in code, see run_question).

The two agents:
  - data_finder: search_catalog, inspect_columns, query_soda
  - analyst:     run_sql, validate_data
"""
import json
import os
import re
import time
from datetime import date, timedelta

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool
from dotenv import load_dotenv

import tools

load_dotenv()
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

MAX_ATTEMPTS = 3   # how many different datasets we allow before giving up

# Free LLM tiers allow only a few requests per minute and sometimes say "overloaded".
# We pace our requests, and when the provider still says "try later" we wait or switch model.
MAX_RPM = int(os.environ.get("LLM_MAX_RPM", "6"))   # stay under the free-tier limit (15/min for Gemini)
MAX_TRANSIENT_RETRIES = 4                            # waits / model switches allowed per question
TRANSIENT_MARKERS = ("429", "resource_exhausted", "503", "unavailable", "overloaded", "timed out", "timeout")
SLEEP = time.sleep                                   # a variable so the tests can skip real waiting


# ---- wrap the plain tools so CrewAI can show them to the LLM ------------
# The docstring is what the LLM reads to decide when to use each tool.
@tool("search_catalog")
def t_search_catalog(keyword: str) -> str:
    """Search the NYC Open Data catalog by keyword. Returns lines of: dataset_id | name | description."""
    return tools.search_catalog(keyword)


@tool("inspect_columns")
def t_inspect_columns(dataset_id: str) -> str:
    """List the column names and types of a dataset. Use before querying to check it has the fields you need."""
    return tools.inspect_columns(dataset_id)


def add_date_range(select: str, where: str, group: str) -> str:
    """If the model counts by a category but forgot the dates, add min/max of the date column it filtered on,
    so validate_data can still check the period. Done in code because small models often skip it."""
    if not group or "first_date" in select or "month" in select:
        return select
    match = re.search(r"(\w+)\s*(?:>=|>|between)", where or "", re.I)
    if not match:
        return select
    col = match.group(1)
    return f"{select}, min({col}) as first_date, max({col}) as last_date"


@tool("query_soda")
def t_query_soda(dataset_id: str, select: str, where: str = "", group: str = "") -> str:
    """Load a summary of a dataset into table data. select is the SoQL select, where is the filter, group is the SoQL group by."""
    try:
        return tools.query_soda(dataset_id, add_date_range(select, where, group), where, 50000, group)
    except Exception as e:   # never fail silently: show the error in the step trace and to the model
        tools.log_step("query_soda", {"dataset_id": dataset_id, "select": select}, f"ERROR: {e}")
        return f"ERROR: {e}"


@tool("run_sql")
def t_run_sql(sql: str) -> str:
    """Run DuckDB SQL on the loaded table `data`. All columns are text, so use TRY_CAST for dates and numbers."""
    return tools.run_sql(sql)


@tool("validate_data")
def t_validate_data(date_column: str, expected_start: str, expected_end: str, min_rows: int = 100) -> str:
    """Check the loaded data has enough rows and covers the needed dates (YYYY-MM-DD). Returns PASS or FAIL."""
    return tools.validate_data(date_column, expected_start, expected_end, min_rows)


# ---- the model ----------------------------------------------------------
# LLM_MODEL in .env may list several models separated by commas. The first is used;
# if the provider is overloaded or rate-limited, we move on to the next one.
MODELS = [m.strip() for m in os.environ.get("LLM_MODEL", "gemini/gemini-3.5-flash-lite").split(",") if m.strip()]
MODEL_STATE = {"index": 0}


def current_model() -> str:
    return MODELS[MODEL_STATE["index"]]


def make_llm() -> LLM:
    """The model comes from .env (LLM_MODEL), so switching providers needs no code change."""
    return LLM(model=current_model(), temperature=0)


# ---- build one attempt: stage 1 finder crew, then stage 2 analyst crew ----
FINDER_TRIES = 2   # the finder must actually load data; if it stops early we send it back (in code)


def finder_crew(question: str, excluded: list[str], nudge: str = "") -> tuple[Crew, Task]:
    llm = make_llm()
    today = date.today().isoformat()
    data_finder = Agent(
        role="Data finder",
        goal="Find the NYC Open Data dataset that can answer the question and load the needed rows.",
        backstory=(
            "You know NYC Open Data well. You always check a dataset's columns before downloading from it. "
            "You copy dataset ids exactly from search results and never invent one. "
            "Hint: NYC 311 complaints (noise, rodents, heating, etc.) are in 'erm2-nwe9' (311 Service Requests from 2020 to Present); "
            "its columns include created_date, complaint_type, descriptor, borough, incident_zip."
        ),
        tools=[t_search_catalog, t_inspect_columns, t_query_soda],
        llm=llm, max_iter=14, allow_delegation=False, verbose=False,
    )
    find_task = Task(
        description=(
            f"Question: {question}\nToday's date: {today}\n"
            f"Datasets you must NOT use (already failed): {excluded or 'none'}\n\n"
            "Work fast: at most 2 searches, then inspect_columns, then query_soda. Searching again and again is a mistake.\n"
            "1. search_catalog for a dataset that fits (a keyword like '311' or 'service requests' works best).\n"
            "2. inspect_columns to confirm it has the fields needed (a date column and the grouping column).\n"
            "   If it lacks a needed field, search for a different dataset.\n"
            "3. query_soda to load a SUMMARY, counted on the server. Pick ONE pattern:\n"
            "   a) totals by a category (borough, zip, complaint type): select=\"borough, count(*) as n, min(created_date) as first_date, max(created_date) as last_date\", group=\"borough\"\n"
            "   b) only when the question is about months or trends: select=\"date_trunc_ym(created_date) as month, count(*) as n\", group=\"month\" (do not add a second grouping column, it is too slow)\n"
            "   and a where filter for the date range and the topic (e.g. complaint_type like 'Noise%').\n"
            "   Never download raw rows for a whole year. If query_soda returns ERROR, read the message and fix the query.\n"
            "   Always load the WHOLE period the question asks about (a year means January to December). If a query times out,\n"
            "   drop extra columns, never shorten the period.\n"
            "You are NOT done until query_soda has said 'rows loaded'. Do not answer the question yourself.\n"
            + nudge
        ),
        expected_output="The exact text that query_soda returned (it starts with a number and the words 'rows loaded').",
        agent=data_finder,
    )
    crew = Crew(agents=[data_finder], tasks=[find_task], process=Process.sequential, verbose=False, max_rpm=MAX_RPM)
    return crew, find_task


def analyst_crew(question: str, found: str) -> Crew:
    llm = make_llm()
    today = date.today().isoformat()
    columns = tools.STATE["df"].columns if tools.STATE["df"] is not None else []
    analyst = Agent(
        role="Data analyst",
        goal="Answer the question with SQL on the loaded data, and verify the data before answering.",
        backstory="You are careful. You never answer before validate_data returns PASS.",
        tools=[t_run_sql, t_validate_data],
        llm=llm, max_iter=8, allow_delegation=False, verbose=False,
    )
    analyze_task = Task(
        description=(
            f"Question: {question}\nToday's date: {today}\n"
            f"The data finder reported: {found}\nThe table `data` has these columns: {columns}\n"
            "Use run_sql on table `data` to answer the question.\n"
            "The data IS already loaded. Only reply RETRY if validate_data returns FAIL or the columns cannot answer the question.\n"
            "The column n is text: use SUM(TRY_CAST(n AS BIGINT)).\n"
            "BEFORE answering, call validate_data with date_column='first_date' if that column exists, otherwise 'month'; "
            "expected_start and expected_end are dates (YYYY-MM-DD) for the period the question needs; min_rows=3.\n"
            "If validate_data returns FAIL, or the data cannot answer the question, reply exactly:\n"
            "RETRY: <one-sentence reason>\n"
            "Otherwise reply with:\n"
            "ANSWER: <2-4 sentence plain-English explanation that quotes the key numbers>\n"
            "The last run_sql result is shown as the chart, so your LAST run_sql call must return "
            "a label column and one number column. When the question compares years (e.g. 2025 vs 2024), return the label "
            "plus ONE number column PER YEAR (e.g. month, y2024, y2025), never one total for both years. "
            "Do not write any SQL inside your ANSWER text.\n"
            "For that chart, return ALL the groups (e.g. all 12 months, or up to 20 categories), not just the winner. "
            "Only use LIMIT when the question asks for a top N (e.g. top 5). For months, order by month."
        ),
        expected_output="Either 'ANSWER: ...' or 'RETRY: ...'",
        agent=analyst,
    )
    return Crew(agents=[analyst], tasks=[analyze_task], process=Process.sequential, verbose=False, max_rpm=MAX_RPM)


def load_data_directly(question: str, found: str) -> bool:
    """Last resort when the finder agent keeps skipping query_soda: ask the model (one plain call,
    no tools) for the SoQL query as JSON, then run query_soda ourselves. Logged as a step."""
    ids = re.findall(r"\b[a-z0-9]{4}-[a-z0-9]{4}\b", found)
    dataset_id = ids[0] if ids else "erm2-nwe9"
    prompt = (
        f"Question: {question}\nToday's date: {date.today().isoformat()}\nDataset id: {dataset_id}\n"
        "Write ONE SoQL query that counts the rows needed to answer the question. Reply with JSON only, keys select, where, group.\n"
        "For totals by a category use select: <column>, count(*) as n, min(created_date) as first_date, max(created_date) as last_date  and group: <column>\n"
        "For month trends use select: date_trunc_ym(created_date) as month, count(*) as n  and group: month\n"
        "where filters the dates and the topic, e.g. created_date between '2025-01-01T00:00:00' and '2025-12-31T23:59:59' and complaint_type like 'Noise%'\n"
        "Columns you may use: created_date, complaint_type, descriptor, borough, incident_zip, status, city."
    )
    try:
        reply = str(make_llm().call(prompt))
        spec = json.loads(re.search(r"\{.*\}", reply, re.S).group(0))
        tools.log_step("fallback_loader", {"dataset_id": dataset_id}, "Finder skipped query_soda, so the code runs the query the model wrote")
        tools.query_soda(dataset_id, add_date_range(spec["select"], spec.get("where", ""), spec.get("group", "")), where=spec.get("where", ""), limit=50000, group=spec.get("group", ""))
    except Exception as e:
        if is_transient(e):
            raise                                   # let run_question wait / switch model
        tools.log_step("fallback_loader", {"dataset_id": dataset_id}, f"ERROR: {e}")
    return tools.STATE["df"] is not None


class Attempt:
    """One attempt = finder (must load data) then analyst. kickoff() returns the analyst's text."""

    def __init__(self, question: str, excluded: list[str]):
        self.question, self.excluded = question, excluded

    def kickoff(self) -> str:
        found = ""
        for i in range(FINDER_TRIES):
            nudge = "" if i == 0 else "\nYOUR LAST TRY NEVER CALLED query_soda. Call query_soda now. Do not stop before it says 'rows loaded'."
            crew, _ = finder_crew(self.question, self.excluded, nudge)
            found = str(crew.kickoff()).strip()
            if tools.STATE["df"] is not None:
                break
            tools.log_step("finder_stopped_early", {"try": i + 1}, f"Finder finished without loading data. It said: {found[:300]}")
        if tools.STATE["df"] is None and not load_data_directly(self.question, found):
            return "RETRY: the data finder never loaded any data."
        return str(analyst_crew(self.question, found).kickoff()).strip()


def build_crew(question: str, excluded: list[str]) -> Attempt:
    return Attempt(question, excluded)


# ---- the loop -----------------------------------------------------------
def validation_passed() -> bool:
    """The check before finishing: the LAST validate_data call must have returned PASS."""
    checks = [s for s in tools.STEP_LOG if s["tool"] == "validate_data"]
    return bool(checks) and checks[-1]["result"].startswith("PASS")


def period_problem(question: str) -> str:
    """The model chooses the period it validates. Make sure that period covers every year the question names
    (e.g. '2025' means January to December). Returns '' if fine, else the reason."""
    years = sorted(set(re.findall(r"\b(20\d\d)\b", question)))
    checks = [s for s in tools.STEP_LOG if s["tool"] == "validate_data"]
    if not years or not checks:
        return ""
    start = str(checks[-1]["inputs"].get("expected_start", ""))
    end = str(checks[-1]["inputs"].get("expected_end", ""))
    need_start = f"{years[0]}-01-31"
    need_end = min(f"{years[-1]}-12-01", str(date.today() - timedelta(days=31)))
    if start and start > need_start or end and end < need_end:
        return f"The data checked covers {start} to {end}, but the question asks about {', '.join(years)}. Load the whole period."
    return ""


def is_transient(error: Exception) -> bool:
    """True for 'try again later' errors: rate limit (429), overloaded (503), timeouts."""
    text = str(error).lower()
    return any(marker in text for marker in TRANSIENT_MARKERS)


def seconds_to_wait(error: Exception) -> int:
    """Use the delay the provider asks for ('retry in 23s'), else 30 seconds. Never more than 60."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(error)) or re.search(r"retryDelay'?\W+(\d+(?:\.\d+)?)s", str(error))
    return min(int(float(match.group(1))) + 2, 60) if match else 30


def recover_from_transient(error: Exception) -> None:
    """Switch to the next model if there is one, otherwise wait and let the caller try again."""
    if MODEL_STATE["index"] + 1 < len(MODELS):
        MODEL_STATE["index"] += 1
        tools.log_step("switch_model", {"reason": str(error)[:150]}, f"Provider busy. Switching to {current_model()}")
    else:
        seconds = seconds_to_wait(error)
        tools.log_step("wait", {"reason": str(error)[:150]}, f"Provider busy. Waiting {seconds} s, then trying again")
        SLEEP(seconds)


def run_question(question: str) -> dict:
    """Run the agents. Returns {answer, chart (DataFrame or None), dataset, attempts, steps, status}."""
    tools.reset_state()
    MODEL_STATE["index"] = 0               # every question starts with the first model
    excluded: list[str] = []
    reason = ""
    transient_used = 0
    attempt = 1
    while attempt <= MAX_ATTEMPTS:
        tools.STATE["df"] = None           # fresh data for each attempt
        tools.STATE["last_result"] = None
        tools.log_step("attempt", {"number": attempt, "excluded_datasets": list(excluded)},
                       f"Starting attempt {attempt} with {current_model()}")
        try:
            text = str(build_crew(question, excluded).kickoff()).strip()
        except Exception as e:
            if is_transient(e) and transient_used < MAX_TRANSIENT_RETRIES:
                transient_used += 1        # provider is busy: wait or switch model, redo the SAME attempt
                recover_from_transient(e)
                continue
            return _result("error", f"The agent failed: {e}", attempt)   # report it instead of crashing the app

        problem = period_problem(question) if text.startswith("ANSWER:") else ""
        if text.startswith("ANSWER:") and validation_passed() and not problem:
            answer = re.split(r"\n\s*(?:SELECT|WITH)\b", text[len("ANSWER:"):], flags=re.I)[0].strip()   # drop any SQL the model pasted
            return _result("ok", answer, attempt)

        # Not accepted: remember why, ban this dataset, try another
        if problem:   # right dataset, wrong period: try again WITHOUT banning the dataset
            reason = problem
            tools.log_step("retry", {"reason": reason}, f"Attempt {attempt} rejected: {reason}")
            attempt += 1
            continue
        if text.startswith("ANSWER:"):
            reason = "The agent answered without a passing validate_data check, so the answer was rejected."
        else:
            reason = text[len("RETRY:"):].strip() if text.startswith("RETRY:") else text[:200]
        tools.log_step("retry", {"reason": reason}, f"Attempt {attempt} rejected: {reason}")
        if tools.STATE["dataset_id"]:
            excluded.append(tools.STATE["dataset_id"])
        attempt += 1

    return _result("failed", f"No dataset could answer this after {MAX_ATTEMPTS} attempts. Last reason: {reason}", MAX_ATTEMPTS)


def _result(status: str, answer: str, attempts: int) -> dict:
    return {
        "status": status,
        "answer": answer,
        "chart": tools.STATE["last_result"],
        "dataset": tools.STATE["dataset_id"],
        "attempts": attempts,
        "steps": list(tools.STEP_LOG),
    }
