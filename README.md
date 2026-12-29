# City Open-Data Analyst Agent

Ask a civic question in plain English (for example, "Which boroughs had the most noise complaints in 2025?"). Two AI agents find a dataset on NYC Open Data, query it, check that the data is good enough, and answer with a chart and a short explanation. The app shows every step the agents take.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/akansha040903/city-agent/blob/main/demo.ipynb)
![Python](https://img.shields.io/badge/Python-3.12-blue) ![CrewAI](https://img.shields.io/badge/agents-CrewAI-orange) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![Tests](https://img.shields.io/badge/offline%20tests-pytest-green)

## Results at a glance
- **15/16 correct (94%)** on a hand-checked evaluation set of 16 civic questions ([full results](eval_results.md)).
- **Self-correcting:** when a dataset fails the data-quality check, the agents ban it and try another (up to 3 attempts). One evaluation question needed a second attempt and still passed.
- **Checked answers only:** an answer is rejected in code unless the validation check passes and the data covers the full period the question asks about.
- **Runs free** on Gemini's free tier; one question takes about 6 to 15 LLM calls.

**Example**
> **Q:** Which borough had the most noise complaints in 2025?
> **A:** In 2025, the Bronx had the most noise complaints with 278,958 complaints recorded. Brooklyn followed in second place with 200,007 complaints...

## Key challenges solved
- **The model graded its own homework.** An answer passed validation while covering only January of the year asked, because the model chose the period it checked. Fix: a check in code (`period_problem()`) that the validated dates cover the year in the question.
- **A year of 311 data is too big to download.** Fix: count on NYC's server with SoQL `$group`, so a year of complaints arrives as a few summary rows with first and last dates for validation.
- **A small free model skipped steps** (invented dataset ids, never loaded data). Fix: enforced in code: the finder is sent back if no data was loaded, with a fallback that runs the model's query directly.
- **Free-tier rate limits.** Fix: pacing (6 calls a minute), waiting the time the provider asks for, and switching to a fallback model.
- **A hidden UI bug made every tool look failed** (Streamlit cannot draw from CrewAI's threads). Fix: drawing errors are ignored and the full step trace is shown after each run.

Details, with before and after: [FAILURE_LOG.md](FAILURE_LOG.md).

## Demo

Question: "How did monthly noise complaints change in 2025 compared with 2024?" Answered in 1 attempt (6 steps).

![Question and answer](docs/demo-question.png)

![2024 vs 2025 by month](docs/demo-chart.png)

![Result table](docs/demo-table.png)

## Why this is an agent, not a pipeline
1. **Tools, chosen by the model.** The LLM decides which of five tools to call and in what order.
2. **A loop driven by results.** If validation fails or the dataset cannot answer the question, that dataset is banned and the agents try another one (up to 3 attempts).
3. **A check before finishing.** `validate_data` (row count and date coverage) must return PASS, or the answer is rejected in code (`validation_passed()` in `agents.py`). The code also checks that the period validated covers the year the question asks about (`period_problem()`).

## Architecture

```mermaid
flowchart TD
    U[Streamlit app.py<br/>question + Ask button] --> R[run_question<br/>agents.py]
    R --> F[Data finder agent<br/>CrewAI + Gemini]
    F -->|search_catalog / inspect_columns / query_soda| N[(NYC Open Data<br/>Socrata SODA API)]
    F --> L{Data loaded?}
    L -- no --> F
    L -- yes --> A[Analyst agent<br/>CrewAI + Gemini]
    A -->|run_sql DuckDB / validate_data Polars| D[(table data)]
    A --> C{validate_data PASS<br/>and full period?}
    C -- no: try again / other dataset, max 3 --> R
    C -- yes --> O[Answer + chart + full step trace<br/>app.py]
```

## Files
| File | What it does |
|---|---|
| `tools.py` | The 5 plain-Python tools, a step log, and a disk cache. No LLM calls here. |
| `agents.py` | The two CrewAI agents, the model setting, and the retry loop (`run_question`). |
| `app.py` | Streamlit UI: question box, live step trace, answer, chart. |
| `tests/` | Offline tests (fake API data, scripted fake agents). No internet or LLM key needed. |
| `eval.py` | Evaluation set: 16 questions with expected answers found by hand-written queries, and the agent's score. |
| `FAILURE_LOG.md` | Failures found during testing, why they happened, and the fixes (before and after). |
| `Dockerfile` | Packages the app. |
| `demo.ipynb` | One-click Colab demo: installs the app and opens the website. |
| `scripts/` | Setup checks (`check_setup.py`, `check_gemini.py`) and the first hand-written API exploration (`step1_explore.py`). |

## Tools and why
| Tool | Why it is used |
|---|---|
| CrewAI | Runs the data finder and analyst agents and lets the LLM call tools |
| Socrata SODA API | Free NYC Open Data source (an app token is optional and raises the rate limit) |
| DuckDB | SQL on the downloaded rows |
| Polars | Holds the downloaded rows as a DataFrame (DuckDB queries it directly), parses dates for the validation check, and sorts the counts for the evaluation set. Most counting happens on NYC's server (SoQL `$group`) because a year of raw 311 rows is too big to download. |
| Streamlit | The GUI, including the live step trace |
| Docker | Packaging, so the app runs with one command |

## Run it
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                # offline tests, should all pass
cp .env.example .env               # then fill in your keys and LLM_MODEL
python -m streamlit run app.py     # on Windows, if streamlit.exe is blocked
```

### With Docker
```bash
docker build -t city-agent .
docker run --env-file .env -p 8501:8501 city-agent
```
Then open http://localhost:8501.

## Evaluation
`python eval.py` runs 16 civic questions. For each one, the expected answer (for example "BRONX" or "January") comes from a hand-written SoQL query, with no LLM. A case passes when the agent finishes with a passing validation check and its answer names the expected label. Results are saved to `eval_results.md`.

- **Score: 15/16 (94%)** on Gemini `gemini-3.5-flash-lite`, run on 2026-12-01. Full table in [eval_results.md](eval_results.md). The one miss: "Which month of 2025 had the most rodent complaints?" The expected answer was June; the agent said August.

## Failure log
See [FAILURE_LOG.md](FAILURE_LOG.md). Main story: an answer passed validation while covering only January of the year asked; fixed with a period check in code.

## Model and approximate cost
- Model: **Google Gemini `gemini-3.5-flash-lite`** (falls back to `gemini-3.1-flash-lite` if the first is rate-limited)
- Approximate cost: **$0 on Gemini's free tier.** One question uses roughly 6-15 LLM calls, more if a retry happens. The free tier is limited per minute and per day, so the app paces itself (`LLM_MAX_RPM`, default 6).

## Data
NYC Open Data, 311 Service Requests (`erm2-nwe9`), through the free Socrata SODA API (an app token is optional). Terms of use: https://www.nyc.gov/html/data/terms.html (data is provided as information, without warranty; agencies may update it at any time). Only counts are shown, no personal data. API keys live in `.env`, which is listed in `.gitignore` and never committed.

## License
MIT, see [LICENSE](LICENSE).

## AI coding assistant
Code was written with the help of Claude (Anthropic), then run and tested by the author.
