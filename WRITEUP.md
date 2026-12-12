# Talent Market Scout: write-up

## Architecture
A LangGraph `StateGraph` over a typed `ScoutState`. Nodes: `assess_request`, `clarify`, `plan_search`, `approve_plan`, `fetch_postings`, `broaden`, `analyse_batch`, `compute_stats`, `write_brief`.
State fields: `raw_request` (user text), `qa` + `clarify_rounds` + `pending_questions` (pause bookkeeping), `request` (parsed), `search_plan`, `retry_count`, `postings` (deduped and relevant), `extractions` (reducer-appended by parallel branches), `stats` (computed numbers), `brief` / `brief_markdown`, `run_notes` (audit trail; reducer-appended). Only lists written by several nodes or parallel branches use reducers.
Both routing decisions live in conditional edges: clear vs ask (`route_after_assess`) and enough postings vs broaden vs fan out (`route_after_fetch`, which also returns `Send` objects for parallel batches).
Key choice: the LLM does what it is good at (parsing intent, choosing tool calls, extracting skills, writing prose) and Python does everything numeric. Insight evidence counts are derived from the category-specific computed metrics; the LLM-provided count is not trusted. Claims that cannot be mapped to a measurable metric are omitted. Confidence denominators are metric-specific: all relevant postings for demand/pay disclosure and analysed postings for skills.

## Human-in-the-loop
Pause 1 is in `clarify`: `interrupt({"questions": [...]})` suspends the run and the MemorySaver checkpoints the state under the thread id. The caller resumes with `Command(resume=[answers])` on the same thread; the node re-executes from its start (so it has no side effects before the interrupt), records the Q&A and loops back to `assess_request`, which re-checks the request. A cap of 2 rounds prevents endless questioning; after that the agent proceeds on stated assumptions. Pause 2 (`approve_plan`, optional) lets the user approve or edit the search plan, validated against the `SearchPlan` schema.

## Failure modes (honest)
- **Skill undercounting**: the API truncates descriptions, so skill shares are lower bounds and may favour skills mentioned early.
- **Relevance filter is crude**: a title token/fuzzy match drops legitimate alternative titles and can keep loosely related ones; "relevant" counts are therefore approximate.
- **Salary**: mostly undisclosed in some markets; the hourly/annual heuristic (below 500 = hourly) can misclassify unusual currencies; monthly pay is not handled. Disclosure coverage includes all employer-disclosed values, while the median and quartiles use the post-outlier sample.
- **Hiring outlook is a judgement** from postings volume, employer concentration and pay, with no supply-side data, so it can be wrong; the confidence tags do not cover it. Below 15 relevant postings it is marked not assessable; if there are no results, `Competitive` is present only as a schema-required placeholder and must not be interpreted as an assessment.
- **Clarification quality** depends on the LLM's ambiguity judgement; it may over- or under-ask.
- **Testing**: unit tests mock the LLM and API; end-to-end behaviour against live services depends on keys and API limits and should be sampled manually.
- `MemorySaver` loses paused runs on restart.

## What's next
Fetch full descriptions for better skill extraction; semantic (embedding) relevance filtering; salary normalisation with explicit currency/period detection; a LangGraph Store for remembered preferences (currency, location); a persistent checkpointer; LLM-as-judge evals over saved briefs; caching of API results; and a deployed UI.
