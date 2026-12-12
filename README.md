# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph + LangChain** that turns a hiring request ("Data Analyst, Bangalore")
into an evidence-backed market brief: how many jobs are open, what they pay, which skills employers want, and how hard the role is to hire.

## What it does
1. **Intake**: parses the request into role, location, country, seniority, work mode.
2. **Clarify (pause 1)**: if role or location is ambiguous, the graph calls `interrupt()` with 1-3 questions and resumes with `Command(resume=...)` on the same thread. Clear requests skip the pause.
3. **Plan + approve (pause 2, optional)**: drafts a search plan (title variants, location, date range); the user can approve or edit it.
4. **Fetch**: the model decides how to call the `search_jobs` tool (Adzuna API, `@tool`), results are deduped and relevance-filtered. If fewer than 15 relevant postings, it broadens the search, at most twice.
5. **Analyse**: postings are split into batches of 50 and analysed in parallel with LangGraph's `Send` API. The LLM only extracts skills; all counting, salary and recency maths is done in Python.
6. **Brief**: a Pydantic-structured brief (summary, insights with confidence tags, recommendations, hiring outlook, run notes) as JSON and Markdown.

```
START -> assess_request -(unclear)-> clarify[interrupt] -> assess_request
              | (clear)
              v
        plan_search -> approve_plan[interrupt, optional] -> fetch_postings -(too few, retries<2)-> broaden -> fetch_postings
                                                                |
                                          Send x N batches -> analyse_batch -> compute_stats -> write_brief -> END
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     
```
Provider is set with `LLM_PROVIDER` (`anthropic`, `openai`, or `google`); `MODEL` and `FALLBACK_MODEL` are optional overrides. The matching provider integration packages are included in `requirements.txt`.

## Run
```bash
python run_cli.py "Data Analyst, Bangalore" --out samples/clear_request
python run_cli.py "Engineer, Texas" --out samples/ambiguous_request          
python run_cli.py "Data Analyst, Bangalore" --approve-plan                    
streamlit run app.py                                                         
pytest -q                                                                
```
Each run saves `brief.json`, `brief.md` and `questions.json` (the clarifying Q&A).

## Design decisions
- **Numbers come from code, not the LLM.** Medians, quartiles, disclosure rate, recency, employer counts and skill counts are computed in `scout/stats.py`; the LLM writes prose from those stats and the full stats ship inside the brief as `evidence`.
- **Confidence tags are set in code** from metric-specific evidence: demand and salary disclosure use all relevant postings as the denominator; skill claims use postings whose descriptions were analysed. High = at least 30 supporting postings and at least 30% of the relevant denominator; Medium = at least 10; Low = fewer. The LLM's claimed evidence counts are ignored. Unsupported or unquantifiable insight claims are omitted rather than assigned invented support.
- **Salary**: only employer-disclosed pay is used (Adzuna's predicted salaries are excluded); disclosure rate counts every posting with employer-disclosed pay, even when its value is later excluded as an outlier. Quartiles use the retained sample after outlier filtering. Values under 500 are treated as hourly and annualised at 2080h; outliers beyond 10x the median are dropped; one native currency (from the country) and one period (annual). Requested foreign currency is not converted; that limitation is called out in run notes.
- **Skills** are counted once per posting, with aliases merged (Postgres/PostgreSQL, Power BI/PowerBI...).
- **Vague answers** cannot loop forever: after 2 clarification rounds the agent proceeds on recorded assumptions.
- **Robustness**: API retries with backoff on 429/5xx/timeouts; failed calls are logged to run notes; malformed LLM output is retried, then sent to `FALLBACK_MODEL`, then replaced by a deterministic computed brief. A zero-posting or skipped-search run explicitly marks the hiring outlook as not assessed; the required three-label field contains a clearly disclosed schema placeholder only.
- **Country handling**: the agent only searches when the parsed request or search plan resolves to one of the supported Adzuna country codes. It does not silently default an unknown location to the US endpoint.

## Known limitations
- Adzuna returns truncated descriptions (~500 chars), so skill counts are lower bounds.
- Adzuna's `where` matching is loose for small or ambiguous places; relevance filtering is title-based and may drop valid alternative titles.
- Posting counts are a proxy for demand, not for supply of candidates, so the hiring outlook is a judgement from limited signals.
- Pay disclosure varies a lot by country (low in India), which often leaves salary insights at Low confidence.
- The outlook is not assessable below 15 relevant postings. With zero results, the JSON field retains the required `Competitive` enum value as a marked placeholder; consumers should check `hiring_outlook_assessable` before interpreting it.
- `MemorySaver` is in-memory: paused runs are lost if the process restarts (swap in a SQLite/Postgres checkpointer for production).

## Sample runs required for submission
Two sample runs generated using live Adzuna job data are included in the samples/ directory. The clear request demonstrates the direct execution path, while the ambiguous request demonstrates human-in-the-loop clarification and resumption. Market figures represent snapshots from the execution dates and may change over time.

```bash
python run_cli.py "Data Analyst, Bangalore" --out samples/clear_request
python run_cli.py "Engineer, Texas" --out samples/ambiguous_request
```

Each command writes `brief.json`, `brief.md`, and `questions.json`. Inspect both runs before committing them; the second run must show the actual clarification questions and answers.
