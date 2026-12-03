# Failure log

Real failures found while building and testing the agent, why they happened, and how they were fixed.
The first one is the main failure story for the presentation.

## 1. An answer passed the check but only covered one month (main story)

- **Question:** "What were the top 5 complaint types in Brooklyn in 2025?"
- **Before:** The agent answered "In Brooklyn for January 2025, the top complaint type was Illegal Parking with 17,849 complaints..." and the app accepted it. The question asked about the whole year.
- **Why:** The full-year query was slow, so the model quietly loaded only January. Then it called `validate_data` with the period January 1 to January 31. The check passed, because the model chose the period it was checking.
- **Fix:** A second check in code, `period_problem()` in `agents.py`. If the question names a year, the validated period must cover January to December of that year. If not, the answer is rejected and the agent tries again with the same dataset (not banned). The finder's instructions also say: never shorten the period; if a query is slow, drop extra columns instead.
- **After:** "In 2025, the top complaint type in Brooklyn was Illegal Parking with 227,997 complaints..." (whole year, 1 attempt). A test covers this: `test_answer_for_too_short_period_is_retried_without_banning`.
- **Lesson:** Do not let the model grade its own homework. Checks that matter should be in code.

## 2. Every tool reported an error, even when it worked

- **Before:** `query_soda` said "24 rows loaded", and right after, an empty `ERROR:` step appeared. The model kept searching again and again, and finally said "data was not loaded".
- **Why:** The app drew each step on the page as it happened. CrewAI runs tools in background threads, and Streamlit cannot draw from those threads, so the drawing raised an exception. That exception made each tool look like it had failed.
- **Fix:** `log_step()` in `tools.py` now ignores drawing errors (the step is still saved). The app shows the full step trace after the run.
- **After:** Tools return their real results; questions finish in one attempt. Test: `test_broken_ui_hook_does_not_break_tools`.

## 3. Queries timed out at NYC's server

- **Before:** Counting complaints by month and borough for a year timed out after 60 to 120 seconds. Downloading raw rows was also far too big (hundreds of thousands of rows per year).
- **Why:** Too much work per request for the free SODA API.
- **Fix:** Count on the server with SoQL `$group`, one grouping column at a time. For category questions the query also asks for `min(created_date)` and `max(created_date)` per group, so the date check still works on a small summary. If the model forgets those dates, `add_date_range()` adds them in code.
- **After:** The borough question loads 6 summary rows with first and last dates, and validation passes.

## 4. The free LLM tier ran out

- **Before:** `429 RESOURCE_EXHAUSTED` errors. One model hit its daily limit (about 20 requests a day on the free tier); the others hit the per-minute limit (15 a minute).
- **Why:** One question needs about 6 to 15 LLM calls, plus retries.
- **Fix:** The app paces itself (`LLM_MAX_RPM`, default 6 calls a minute), waits the time the provider asks for, and switches to the next model in `LLM_MODEL` when one is busy.
- **After:** Questions finish without rate-limit errors at normal use.

## 5. The finder agent skipped loading data

- **Before:** The finder searched the catalog 7 times, invented dataset ids that do not exist, and finished without ever calling `query_soda`.
- **Why:** A small, cheap model does not always follow multi-step tool instructions.
- **Fix:** Enforced in code. After the finder runs, the code checks whether data was loaded; if not, it sends the finder back once with a stronger instruction. As a last resort, the code asks the model for the query as JSON and runs `query_soda` itself (logged as `fallback_loader`).
- **After:** Data is loaded every time in recent runs.

## 6. The one evaluation miss (open)

- **Question:** "Which month of 2025 had the most rodent complaints?"
- **What happened:** The expected answer (hand-written query, `complaint_type = 'Rodent'`) is June. The agent answered August, with 3,388 complaints, and its validation passed.
- **Why:** Not confirmed yet. The likely cause is that the agent filtered rodent complaints differently from the expected-answer query (for example a looser text match), so it counted a different set of rows. The validation checks dates and row counts, not which rows were counted.
- **Possible fix:** Have `validate_data` (or a new check) compare the agent's filter with the complaint types that actually exist in the data, and save the agent's query in `eval_results.md` so a miss can be diagnosed.
