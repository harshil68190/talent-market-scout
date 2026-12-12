"""Graph nodes and routing functions."""
import json
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send, interrupt

from . import llm as L
from . import stats as S
from .brief import assemble_brief, template_brief, to_markdown
from .schemas import BatchExtraction, BriefDraft, ClarityCheck, SearchPlan
from .tools import search_jobs

MIN_POSTINGS, MAX_RETRIES, MAX_CLARIFY_ROUNDS, BATCH_SIZE, MAX_POSTINGS = 15, 2, 2, 50, 600

ASSESS_SYS = """You parse hiring requests for a talent-market agent. Extract role, location, Adzuna country code, seniority, work_mode, currency.
Set is_clear=false ONLY if the role or location is genuinely ambiguous in a way that changes the search (e.g. 'Engineer' with no discipline,
a place that could mean a whole state or one city, or no location). Never ask about optional details. If not clear, give 1-3 short targeted questions.
If clarification answers are present, incorporate them. If an answer is still vague, make a reasonable assumption and list it under assumptions
instead of asking again, unless role or location is still unusable. Always list assumptions you make."""
PLAN_SYS = "Draft a job-postings search plan: 3-5 title variants (synonyms/common alternative titles), location string for the API, country code, max_days_old (default 30), target_postings."
BROADEN_SYS = """The previous search returned too few relevant postings. Produce a broader plan.
Retry 1: add more title variants and double max_days_old. Retry 2: also widen the location (city -> state/region, or country-wide with an empty 'where')
and drop seniority words from titles. Keep the same country."""
FETCH_SYS = "You fetch job postings. Call the search_jobs tool once per title variant in the plan (max 5 calls), using the plan's where/country/max_days_old."
EXTRACT_SYS = """For each job posting, list the distinct technical/professional skills, tools or technologies it explicitly names (max 12), using canonical names
(e.g. 'PostgreSQL' not 'Postgres'). Only use what is in the text; do not guess. Return one item per posting id."""
BRIEF_SYS = """You write a talent market brief for a customer success manager. You get precomputed stats (JSON). Use ONLY numbers present in the stats; never invent figures.
Write 3-6 insights across demand, compensation and skills; set evidence_count to the posting count from the stats that backs each insight.
Choose lead_skills only from stats.skills. Pick hiring_outlook: Favourable (plenty of talent vs demand, standard pay competitive), Competitive (many employers
chasing the same profile), Hard to fill (scarce talent or high demand). If data is thin or pay is mostly undisclosed, say so in the summary."""


def assess_request(state):
    rounds = state.get("clarify_rounds", 0)
    qa = "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in state.get("qa", [])) or "(none)"
    check = L.structured(ClarityCheck, [SystemMessage(ASSESS_SYS),
                         HumanMessage(f"Request: {state['raw_request']}\nClarifications so far:\n{qa}")])
    req = check.request.model_dump()
    req["role"] = req["role"] or state["raw_request"]
    notes = [f"Assumption: {a}" for a in check.assumptions]
    unclear = not check.is_clear
    if unclear and rounds >= MAX_CLARIFY_ROUNDS:
        unclear = False
        notes.append("Still ambiguous after the maximum number of clarifying rounds; proceeding on the assumptions above.")
    qs = [q for q in check.questions if q.strip()][:3] or ["Could you be more specific about the role and the location?"]
    return {"request": req, "needs_clarification": unclear, "pending_questions": qs if unclear else [], "run_notes": notes}


def route_after_assess(state):
    return "clarify" if state.get("needs_clarification") else "plan_search"


def clarify(state):
    """HITL pause #1. interrupt() re-runs this node on resume, so nothing with side effects happens before it."""
    qs = state["pending_questions"]
    answers = interrupt({"type": "clarify", "questions": qs})
    if isinstance(answers, str):
        answers = [answers]
    answers = list(answers) + [""] * (len(qs) - len(answers))
    pairs = [{"question": q, "answer": str(a)} for q, a in zip(qs, answers)]
    return {"qa": pairs, "clarify_rounds": state.get("clarify_rounds", 0) + 1,
            "run_notes": [f"Asked: {p['question']} -> Answer: {p['answer'] or '(no answer)'}" for p in pairs]}


def plan_search(state):
    req = state["request"]
    plan = L.structured(SearchPlan, [SystemMessage(PLAN_SYS), HumanMessage(json.dumps(req))])
    requested_country = str(req.get("country") or "").lower().strip()
    planned_country = str(plan.country or "").lower().strip()
    country = requested_country if requested_country in S.CURRENCY else planned_country
    if country not in S.CURRENCY:
        # Do not silently send a location to the US endpoint or report USD for another market.
        return {
            "search_plan": {"title_variants": [], "where": req.get("location", ""),
                            "country": "", "max_days_old": plan.max_days_old,
                            "target_postings": plan.target_postings, "rationale": "Search skipped: unsupported country."},
            "search_unavailable": True,
            "retry_count": 0,
            "run_notes": ["Search was not run because the request and search plan did not resolve to a supported Adzuna country code. Supported codes: "
                          + ", ".join(sorted(S.CURRENCY)) + ". Specify the country explicitly and retry."],
        }
    plan.country = country
    return {"search_plan": plan.model_dump(), "search_unavailable": False, "retry_count": 0}


def approve_plan(state):
    """Optional HITL pause #2: approve or edit the search plan. Resume with {'approved': True} or {'plan': {...}}."""
    if not state.get("approve_plan") or state.get("search_unavailable"):
        return {}
    decision = interrupt({"type": "approve_plan", "plan": state["search_plan"]})
    if isinstance(decision, dict) and decision.get("plan"):
        try:
            return {"search_plan": SearchPlan(**decision["plan"]).model_dump(), "run_notes": ["User edited the search plan."]}
        except Exception:
            return {"run_notes": ["User plan edit was invalid; kept the original plan."]}
    return {"run_notes": ["User approved the search plan."]}


def fetch_postings(state):
    plan, attempt = state["search_plan"], state.get("retry_count", 0)
    if state.get("search_unavailable"):
        return {"postings": [], "run_notes": ["Jobs API fetch skipped because no supported country code was resolved."]}
    notes, new = [], []
    try:
        msg = L.get_llm().bind_tools([search_jobs]).invoke(
            [SystemMessage(FETCH_SYS), HumanMessage(json.dumps({"plan": plan, "attempt": attempt}))])
        calls = [c for c in (msg.tool_calls or []) if c["name"] == "search_jobs"]
    except Exception as e:
        calls = []
        notes.append(f"Tool-calling model failed ({e}); searched directly from the plan.")
    if not calls:
        calls = [{"args": {"what": v}} for v in plan["title_variants"][:4]]
    for c in calls[:6]:
        args = {"where": plan["where"], "max_days_old": plan["max_days_old"], **c["args"], "country": plan["country"]}
        try:
            new += search_jobs.invoke(args)
        except Exception as e:
            notes.append(f"Jobs API call failed for '{args.get('what')}': {e}")
    merged = S.dedupe(state.get("postings", []) + new)
    relevant = [p for p in merged if S.is_relevant(p["title"], plan["title_variants"])][:MAX_POSTINGS]
    notes.append(f"Fetch attempt {attempt + 1}: {len(new)} raw results, {len(relevant)} unique relevant postings in total "
                 f"({len(merged) - len(relevant)} dropped as irrelevant).")
    return {"postings": relevant, "run_notes": notes}


def broaden(state):
    n = state.get("retry_count", 0) + 1
    plan = state["search_plan"]
    try:
        new = L.structured(SearchPlan, [SystemMessage(BROADEN_SYS),
                           HumanMessage(json.dumps({"retry": n, "found": len(state.get("postings", [])), "previous_plan": plan}))])
        new.country = plan["country"]
        new = new.model_dump()
    except Exception:
        new = {**plan, "max_days_old": plan["max_days_old"] * 2}
        if n == 2:
            new["where"] = ""
    return {"search_plan": new, "retry_count": n,
            "run_notes": [f"Broadened search (retry {n}): {new.get('rationale') or 'widened date range/location'}"]}


def route_after_fetch(state):
    n = len(state.get("postings", []))
    if state.get("search_unavailable"):
        return "compute_stats"
    if n < MIN_POSTINGS and state.get("retry_count", 0) < MAX_RETRIES:
        return "broaden"
    if n == 0:
        return "compute_stats"
    ps = state["postings"]
    return [Send("analyse_batch", {"batch": ps[i:i + BATCH_SIZE]}) for i in range(0, len(ps), BATCH_SIZE)]


def analyse_batch(payload):
    """Runs once per batch, in parallel via Send. Extracts skills only; counting happens in Python."""
    batch = payload["batch"]
    text = "\n".join(f"[id={p['id']}] {p['title']} | {p['description']}" for p in batch)
    try:
        res = L.structured(BatchExtraction, [SystemMessage(EXTRACT_SYS), HumanMessage(text)])
        ids = {p["id"] for p in batch}
        return {"extractions": [{"id": i.id, "skills": i.skills[:12]} for i in res.items if i.id in ids]}
    except Exception as e:
        return {"extractions": [], "run_notes": [f"A batch of {len(batch)} postings could not be analysed for skills: {e}"]}


def compute_stats(state):
    req, ps = state["request"], state.get("postings", [])
    st = S.compute_stats(ps, state.get("extractions", []), state["search_plan"]["country"])
    notes = []
    if len(ps) < MIN_POSTINGS and not state.get("search_unavailable"):
        if any("Jobs API call failed" in item for item in state.get("run_notes", [])) and not ps:
            notes.append("Jobs API errors prevented a reliable search; the available data is insufficient for market conclusions.")
        else:
            notes.append(f"Only {len(ps)} relevant postings after {state.get('retry_count', 0)} broadening retries; findings are directional.")
    if ps and st["n_analysed"] < len(ps):
        notes.append(f"Skills extracted for {st['n_analysed']} of {len(ps)} postings.")
    if st["salary"]["outliers_dropped"]:
        notes.append(f"{st['salary']['outliers_dropped']} salary outliers dropped.")
    notes.append("Salaries use only employer-disclosed pay (Adzuna's predicted salaries excluded); hourly rates annualised at 2080h. "
                 "Disclosure coverage counts all employer-disclosed values, while salary percentiles exclude detected outliers. "
                 "Descriptions are truncated by the API, so skill counts are lower bounds.")
    requested_currency = str(req.get("currency") or "").strip().upper()
    native_currency = st["salary"]["currency"].upper()
    if requested_currency and requested_currency not in {native_currency, "LOCAL CURRENCY"}:
        notes.append(f"Requested display currency {requested_currency} was not converted; salary figures remain in {native_currency}. No FX conversion is implemented.")
    if state.get("search_unavailable"):
        notes.append("No market statistics are available because the jobs search was skipped.")
    return {"stats": st, "run_notes": notes}


def write_brief(state):
    st, req, notes = state["stats"], state["request"], list(state.get("run_notes", []))
    if st["n_postings"] == 0:
        if state.get("search_unavailable"):
            reason = "The jobs search was not run because no supported Adzuna country code was resolved."
        elif any("Jobs API call failed" in item for item in notes):
            reason = "The Jobs API could not be queried reliably; no market conclusions can be drawn from this run."
        else:
            reason = "No relevant postings were found, so no market conclusions can be drawn."
        brief = template_brief(req, st, notes, reason)
    else:
        try:
            draft = L.structured(BriefDraft, [SystemMessage(BRIEF_SYS),
                                 HumanMessage(json.dumps({"request": req, "stats": st}))])
            brief = assemble_brief(draft, st, req, notes)
        except Exception as e:
            brief = template_brief(req, st, notes, f"The LLM could not produce a valid brief ({e}); showing a computed summary.")
    return {"brief": brief.model_dump(), "brief_markdown": to_markdown(brief)}
