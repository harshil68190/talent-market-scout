"""Typed graph state. Reducers (operator.add) are used only where several nodes/branches append."""
from operator import add
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    raw_request: str                       # free-text request exactly as the user typed it
    approve_plan: bool                     # enable the optional 2nd pause (approve/edit search plan)
    qa: Annotated[list[dict], add]         # clarifying Q&A pairs (appended each pause)
    clarify_rounds: int                    # number of pauses so far (capped, so vague answers can't loop forever)
    needs_clarification: bool              # routing flag set by assess_request
    pending_questions: list[str]           # 1-3 questions shown to the user at the pause
    request: dict                          # parsed request: role, location, country, seniority, work_mode, currency
    search_plan: dict                      # title variants, where, country, max_days_old, target_postings
    search_unavailable: bool               # true when no supported Adzuna country code could be resolved
    retry_count: int                       # broaden-and-refetch attempts used (max 2)
    postings: list[dict]                   # deduped, relevance-filtered postings
    extractions: Annotated[list[dict], add]  # per-posting skills; appended by parallel Send branches
    stats: dict                            # numbers computed in Python (salary, recency, employers, skills)
    brief: dict                            # final MarketBrief as a dict
    brief_markdown: str                    # same brief rendered as Markdown
    run_notes: Annotated[list[str], add]   # audit trail: Q&A, assumptions, retries, failures
