# Patch notes

## Correctness fixes
- Salary disclosure counts and disclosure percentage now use all employer-disclosed pay values. Outlier filtering affects only the percentile sample, tracked separately as `n_used`.
- The salary band reports both disclosed and retained sample sizes.
- LLM-provided insight evidence counts are no longer trusted. Counts and confidence tags are derived from the matching computed metric; unquantifiable insight claims are omitted.
- Demand, compensation, and skill confidence use the appropriate metric denominator.
- Zero-result and insufficient-sample briefs mark the hiring outlook as not assessable. The assessment-required three-label enum is retained as an explicitly disclosed placeholder when no defensible classification can be made.
- Unknown Adzuna country codes stop the search with an explanation instead of silently falling back to the US endpoint.
- API failures are reported as unavailable market data, not as proof that no jobs exist.
- Dedupe no longer collapses every posting whose ID is missing into one record.
- Requested foreign currencies are not silently presented as converted; the lack of FX conversion is noted.

## Dependencies and tests
- Added `langchain-google-genai` because the LLM factory already supported the Google provider.
- Added focused calculation/evidence regression tests in `tests/test_stats.py` and expanded graph-flow regression tests in `tests/test_flow.py`.

## Remaining manual submission steps
- Generate the two live sample runs after adding valid LLM and Adzuna credentials; sample market data has deliberately not been fabricated.
- Record the requested 2–3 minute demo walkthrough and publish the repository.
