"""
eval.py - the evaluation set: 16 test questions with expected results, and the agent's score.

How the expected result is found (no LLM involved):
  For every question we write the correct SoQL query by hand, ask NYC Open Data for the counts,
  and let Polars sort them. The top label (e.g. 'BRONX', '10035', 'January') is the expected answer.

How a case passes:
  The agent must finish with status "ok" (validation passed) AND its answer text must name the expected label.

Run:   python eval.py          (all cases, about 25-30 minutes on the free Gemini tier)
       python eval.py 5        (only the first 5 cases)
Results are written to eval_results.md.
"""
import sys
import time
from datetime import date

import polars as pl

import agents
import tools

DATASET = "erm2-nwe9"   # 311 Service Requests from 2020 to Present


def year(y: int) -> str:
    return f"created_date >= '{y}-01-01T00:00:00' and created_date < '{y + 1}-01-01T00:00:00'"


MONTH = "date_trunc_ym(created_date)"

# question, how to group for the expected answer, and the filter
CASES = [
    ("Which borough had the most noise complaints in 2025?", "borough", f"{year(2025)} and complaint_type like 'Noise%'"),
    ("Which zip code had the most rodent complaints in 2025?", "incident_zip", f"{year(2025)} and complaint_type = 'Rodent'"),
    ("What was the most common complaint type in Brooklyn in 2025?", "complaint_type", f"{year(2025)} and borough = 'BROOKLYN'"),
    ("Which month of 2025 had the most heating complaints?", MONTH, f"{year(2025)} and complaint_type = 'HEAT/HOT WATER'"),
    ("Which borough had the most illegal parking complaints in 2025?", "borough", f"{year(2025)} and complaint_type = 'Illegal Parking'"),
    ("What was the most common complaint type in Queens in 2025?", "complaint_type", f"{year(2025)} and borough = 'QUEENS'"),
    ("Which borough had the most rodent complaints in 2025?", "borough", f"{year(2025)} and complaint_type = 'Rodent'"),
    ("Which month of 2025 had the most noise complaints?", MONTH, f"{year(2025)} and complaint_type like 'Noise%'"),
    ("Which zip code had the most noise complaints in 2025?", "incident_zip", f"{year(2025)} and complaint_type like 'Noise%'"),
    ("What was the most common complaint type in the Bronx in 2025?", "complaint_type", f"{year(2025)} and borough = 'BRONX'"),
    ("Which borough had the most heating complaints in 2025?", "borough", f"{year(2025)} and complaint_type = 'HEAT/HOT WATER'"),
    ("Which month of 2025 had the most illegal parking complaints?", MONTH, f"{year(2025)} and complaint_type = 'Illegal Parking'"),
    ("What was the most common complaint type in Manhattan in 2025?", "complaint_type", f"{year(2025)} and borough = 'MANHATTAN'"),
    ("Which borough had the most blocked driveway complaints in 2024?", "borough", f"{year(2024)} and complaint_type = 'Blocked Driveway'"),
    ("What was the most common complaint type in Staten Island in 2024?", "complaint_type", f"{year(2024)} and borough = 'STATEN ISLAND'"),
    ("Which month of 2025 had the most rodent complaints?", MONTH, f"{year(2025)} and complaint_type = 'Rodent'"),
]


def label_text(label: str) -> str:
    """How the label should appear in a plain-English answer: '2025-01-01T00:00:00.000' -> 'january'."""
    try:
        return date.fromisoformat(label[:10]).strftime("%B").lower()
    except ValueError:
        return label.lower()


def expected_answer(group: str, where: str) -> str:
    """The correct top label, found with a hand-written query (no LLM). Polars sorts the counts."""
    tools.query_soda(DATASET, f"{group} as label, count(*) as n", where, 50000, "label")
    df = tools.STATE["df"]
    if df is None:
        raise RuntimeError(f"could not get the expected answer: {tools.STEP_LOG[-1]['result'][:200]}")
    top = (df.with_columns(pl.col("n").cast(pl.Int64))
             .filter(pl.col("label").is_not_null())
             .sort("n", descending=True)
             .row(0, named=True))
    return str(top["label"])


def passes(result: dict, expected: str) -> bool:
    return result["status"] == "ok" and label_text(expected) in result["answer"].lower()


def main(limit: int) -> None:
    rows, passed = [], 0
    cases = CASES[:limit]
    for i, (question, group, where) in enumerate(cases, 1):
        tools.reset_state()
        expected = expected_answer(group, where)
        start = time.time()
        result = agents.run_question(question)
        ok = passes(result, expected)
        passed += ok
        seconds = round(time.time() - start)
        print(f"[{i}/{len(cases)}] {'PASS' if ok else 'FAIL'}  expected={label_text(expected)}  "
              f"attempts={result['attempts']}  {seconds}s  {question}")
        answer = result["answer"].replace("\n", " ").replace("|", "/")[:160]
        rows.append(f"| {i} | {question} | {label_text(expected)} | {'PASS' if ok else 'FAIL'} | "
                    f"{result['attempts']} | {seconds} | {answer} |")
        time.sleep(20)   # give the free LLM tier a breather between questions

    score = f"{passed}/{len(cases)} ({100 * passed / len(cases):.0f}%)"
    with open("eval_results.md", "w", encoding="utf-8") as f:
        f.write(f"# Evaluation results\n\nModel: {agents.MODELS[0]}  \nRun on: {date.today()}  \n"
                f"**Score: {score}**\n\n"
                "| # | Question | Expected (top answer) | Result | Attempts | Seconds | Agent's answer |\n"
                "|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
    print(f"\nScore: {score}. Saved to eval_results.md")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else len(CASES))
