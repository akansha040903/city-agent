"""
tools.py - the 5 plain-Python tools the agents will call.

None of these functions use an LLM. The LLM (via CrewAI) only DECIDES which
tool to call and with what arguments. That keeps the project reliable and
easy to explain.

Tools:
  1. search_catalog   - find datasets in NYC Open Data by keyword
  2. inspect_columns  - list the columns of a dataset
  3. query_soda       - download rows from a dataset (Socrata SODA API)
  4. run_sql          - run SQL (DuckDB) on the downloaded rows
  5. validate_data    - check row count and date coverage before answering

Two helpers:
  - STEP_LOG: every tool call is recorded here so the Streamlit UI can show
    the agent's steps (required by the project instructions).
  - a disk cache so repeated runs don't call the API again.
"""
import hashlib
import json
import os
from pathlib import Path

import duckdb
import polars as pl
import requests

DOMAIN = "data.cityofnewyork.us"
CACHE_DIR = Path(".cache")
HEADERS = {"X-App-Token": os.environ["SOCRATA_APP_TOKEN"]} if os.environ.get("SOCRATA_APP_TOKEN") else {}

# ---- shared state -------------------------------------------------------
STEP_LOG: list[dict] = []          # one entry per tool call
STATE = {"df": None, "dataset_id": None, "last_result": None}   # rows from query_soda, latest SQL result
STEP_HOOK = None   # optional function(step_dict); the Streamlit app sets it to show steps live


def log_step(tool: str, inputs: dict, result: str) -> None:
    """Record a tool call so the UI can display it."""
    step = {"step": len(STEP_LOG) + 1, "tool": tool, "inputs": inputs, "result": result}
    STEP_LOG.append(step)
    if STEP_HOOK:
        try:
            STEP_HOOK(step)
        except Exception:
            pass   # the UI cannot draw from CrewAI's background threads; the step is still in STEP_LOG


def reset_state() -> None:
    """Clear the log and the downloaded data (call before each new question)."""
    STEP_LOG.clear()
    STATE["df"] = None
    STATE["dataset_id"] = None
    STATE["last_result"] = None


# ---- cached HTTP --------------------------------------------------------
def cached_get(url: str, params: dict | None = None):
    """GET a URL and return JSON. Saves the answer on disk, keyed by URL + params."""
    key = hashlib.md5(json.dumps([url, params], sort_keys=True).encode()).hexdigest()
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    r = requests.get(url, params=params, headers=HEADERS, timeout=120)
    try:
        r.raise_for_status()
    except requests.HTTPError as e:
        raise RuntimeError(f"{e} | server said: {r.text[:300]}") from e   # show WHY the server refused
    data = r.json()
    CACHE_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(data))
    return data


# ---- tool 1: catalog search --------------------------------------------
def search_catalog(keyword: str, limit: int = 5) -> str:
    """Search NYC Open Data for datasets matching a keyword. Returns id, name, description."""
    try:
        data = cached_get(
            "https://api.us.socrata.com/api/catalog/v1",
            {"domains": DOMAIN, "q": keyword, "only": "datasets", "limit": limit},
        )
        lines = []
        for item in data.get("results", []):
            res = item["resource"]
            desc = (res.get("description") or "")[:100].replace("\n", " ")
            lines.append(f"{res['id']} | {res['name']} | {desc}")
        out = "\n".join(lines) if lines else "No datasets found. Try a different keyword."
    except Exception as e:  # return the error as text so the agent can react to it
        out = f"ERROR: {e}"
    log_step("search_catalog", {"keyword": keyword}, out)
    return out


# ---- tool 2: column inspector ------------------------------------------
def inspect_columns(dataset_id: str) -> str:
    """List the column names and types of a dataset."""
    try:
        data = cached_get(f"https://{DOMAIN}/api/views/{dataset_id}.json")
        cols = [f"{c['fieldName']} ({c['dataTypeName']})" for c in data.get("columns", [])]
        out = ", ".join(cols) if cols else "No columns found."
    except Exception as e:
        out = f"ERROR: {e}"
    log_step("inspect_columns", {"dataset_id": dataset_id}, out)
    return out


# ---- tool 3: SODA query -------------------------------------------------
def query_soda(dataset_id: str, select: str, where: str = "", limit: int = 5000, group: str = "") -> str:
    """Download rows with SoQL. The rows are stored for run_sql; only a short summary is returned.
    Use `group` to count on the server (SoQL $group) so we download a small summary, not a million rows."""
    params = {"$select": select, "$limit": limit}
    if where:
        params["$where"] = where
    if group:
        params["$group"] = group
    try:
        rows = cached_get(f"https://{DOMAIN}/resource/{dataset_id}.json", params)
        if not rows:
            STATE["df"], STATE["dataset_id"] = None, dataset_id
            out = "0 rows returned. Check the column names and the where clause."
        else:
            df = pl.DataFrame(rows, infer_schema_length=None)
            STATE["df"], STATE["dataset_id"] = df, dataset_id
            out = f"{df.height} rows loaded into table `data`. Columns: {df.columns}. First rows: {df.head(3).to_dicts()}"
    except Exception as e:
        out = f"ERROR: {e}"
    log_step("query_soda", {"dataset_id": dataset_id, "select": select, "where": where, "group": group, "limit": limit}, out)
    return out


# ---- tool 4: local SQL --------------------------------------------------
def run_sql(sql: str) -> str:
    """Run DuckDB SQL on the downloaded rows. They are in a table called `data` (all text columns)."""
    df = STATE["df"]
    if df is None:
        out = "ERROR: no data loaded. Call query_soda first."
    else:
        try:
            con = duckdb.connect()
            con.register("data", df)
            result = con.sql(sql).pl()
            STATE["last_result"] = result
            out = f"{result.height} rows.\n{result.head(20)}"
        except Exception as e:
            out = f"ERROR: {e}"
    log_step("run_sql", {"sql": sql}, out)
    return out


# ---- tool 5: validation check ------------------------------------------
def validate_data(date_column: str, expected_start: str, expected_end: str, min_rows: int = 100) -> str:
    """
    Check the loaded data BEFORE answering:
      - enough rows?
      - does the date column cover the period the question needs?
    Dates are 'YYYY-MM-DD'. Returns PASS or FAIL plus the reason.
    """
    df = STATE["df"]
    # dates may be in the chosen column and/or in first_date / last_date (min/max per group, counted on the server)
    date_cols = [c for c in dict.fromkeys([date_column, "first_date", "last_date"]) if df is not None and c in df.columns]
    if df is None:
        out = "FAIL: no data loaded."
    elif not date_cols:
        out = f"FAIL: column '{date_column}' is not in the loaded data. Columns: {df.columns}"
    else:
        dates = pl.concat([df[c].cast(pl.Utf8).str.slice(0, 10).str.to_date(strict=False) for c in date_cols]).drop_nulls()
        problems = []
        if df.height < min_rows:
            problems.append(f"only {df.height} rows (need at least {min_rows})")
        if dates.len() == 0:
            problems.append("no valid dates in the date column")
        else:
            first, last = str(dates.min()), str(dates.max())
            # allow 31 days of slack at each end (data may not start exactly on day 1)
            if first > _add_days(expected_start, 31):
                problems.append(f"data starts {first}, after the needed start {expected_start}")
            if last < _add_days(expected_end, -31):
                problems.append(f"data ends {last}, before the needed end {expected_end}")
        out = "FAIL: " + "; ".join(problems) if problems else f"PASS: {df.height} rows, dates {first} to {last}"
    log_step("validate_data", {"date_column": date_column, "expected_start": expected_start,
                               "expected_end": expected_end, "min_rows": min_rows}, out)
    return out


def _add_days(date_str: str, days: int) -> str:
    from datetime import date, timedelta
    return str(date.fromisoformat(date_str) + timedelta(days=days))
