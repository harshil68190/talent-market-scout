"""Offline tests: LLM and Jobs API are mocked, so these verify graph wiring, interrupt/resume, routing and stats."""
import re
import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout import llm as L, tools as T, nodes as N, stats as S
from scout.graph import build_graph
from scout.schemas import *
from scout.brief import template_brief


def fake_jobs(n, title="Data Analyst"):
    return [{"id": str(i), "title": f"{title}" if i % 5 else f"Senior {title}", "company": f"Co{i % 7}", "location": f"Loc{i}",
             "created": "2026-12-05T00:00:00Z", "salary_min": 800000 + i * 1000 if i % 3 == 0 else None,
             "salary_max": 1000000 + i * 1000 if i % 3 == 0 else None, "salary_is_predicted": "0",
             "description": "SQL and Postgres, Power BI", "url": ""} for i in range(n)]


class FakeLLM:
    def bind_tools(self, tools): return self
    def invoke(self, msgs):
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "id": "1", "type": "tool_call",
                         "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in"}}])


@pytest.fixture
def mocks(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "x"); monkeypatch.setenv("ADZUNA_APP_KEY", "y")
    state = {"pages": 80}

    def adzuna(country, page, params):   # pages of 50/rest; the model calls the tool once so no overlap
        return {"results": [{"id": j["id"], "title": j["title"], "company": {"display_name": j["company"]},
                             "location": {"display_name": j["location"]}, "created": j["created"], "salary_min": j["salary_min"],
                             "salary_max": j["salary_max"], "salary_is_predicted": j["salary_is_predicted"],
                             "description": j["description"], "redirect_url": ""} for j in (lambda js: js[:50] if page == 1 else js[50:])(fake_jobs(state["pages"]))]}
    monkeypatch.setattr(T, "_adzuna_get", adzuna)
    monkeypatch.setattr(L, "get_llm", lambda: FakeLLM())

    def structured(schema, messages, attempts=2):
        text = messages[-1].content
        if schema is ClarityCheck:
            vague = "Texas" in text and "A:" not in text
            return ClarityCheck(is_clear=not vague, questions=["Which engineering discipline?", "Whole state or a city?"] if vague else [],
                                request=ParsedRequest(role="Data Analyst", location="Bangalore", country="in"),
                                assumptions=["Defaulting to annual INR"])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst", "Business Analyst"], where="Bangalore", country="in")
        if schema is BatchExtraction:
            ids = re.findall(r"\[id=(\w+)\]", text)
            return BatchExtraction(items=[PostingExtraction(id=i, skills=["SQL", "Postgres"] if int(i) % 2 else ["PostgreSQL", "Power BI"]) for i in ids])
        if schema is BriefDraft:
            return BriefDraft(summary="s", insights=[InsightDraft(statement="SQL common", category="skills", evidence_count=999)],
                              job_title="Data Analyst", lead_skills=["PostgreSQL", "madeup"], hiring_outlook="Competitive", outlook_reason="r")
    monkeypatch.setattr(L, "structured", structured)
    return state


def start(g, cfg, req, **kw):
    return g.invoke({"raw_request": req, "postings": [], "retry_count": 0, "clarify_rounds": 0, **kw}, cfg)


def test_clear_request_goes_straight_through(mocks):
    cfg = {"configurable": {"thread_id": "t1"}}
    res = start(build_graph(), cfg, "Data Analyst, Bangalore")
    assert "__interrupt__" not in res
    b = res["brief"]
    assert res["stats"]["n_postings"] == 80 and len(res["extractions"]) == 80       # 2 batches via Send
    sk = {s["skill"]: s["postings"] for s in res["stats"]["skills"]}
    assert sk["PostgreSQL"] == 80                                                  # Postgres/PostgreSQL merged, once per posting
    # The model deliberately claims 999; Python derives the evidence from the matched skill.
    assert b["insights"][0]["evidence_count"] == 40 and b["insights"][0]["confidence"] == "High"
    assert b["recommendations"]["top_skills"] == ["PostgreSQL"]                    # invented skill filtered out
    assert "INR" in b["recommendations"]["salary_band"]


def test_ambiguous_request_pauses_and_resumes_same_thread(mocks):
    g, cfg = build_graph(), {"configurable": {"thread_id": "t2"}}
    res = start(g, cfg, "Engineer, Texas", approve_plan=True)
    p = res["__interrupt__"][0].value
    assert p["type"] == "clarify" and len(p["questions"]) == 2
    res = g.invoke(Command(resume=["Software", "Houston"]), cfg)
    p = res["__interrupt__"][0].value
    assert p["type"] == "approve_plan"                                              # 2nd pause
    res = g.invoke(Command(resume={"approved": True}), cfg)
    assert "__interrupt__" not in res
    assert res["qa"][0]["answer"] == "Software"
    assert any("Asked:" in n for n in res["brief"]["run_notes"])


def test_broadening_is_capped_at_two_retries(mocks):
    mocks["pages"] = 3                                                              # always too few postings
    res = start(build_graph(), {"configurable": {"thread_id": "t3"}}, "Data Analyst, Bangalore")
    assert res["retry_count"] == 2
    assert any("Only 3 relevant postings" in n for n in res["brief"]["run_notes"])


def test_api_failure_does_not_crash(mocks, monkeypatch):
    def boom(*a, **k): raise RuntimeError("HTTP 429")
    monkeypatch.setattr(T, "_adzuna_get", boom)
    res = start(build_graph(), {"configurable": {"thread_id": "t4"}}, "Data Analyst, Bangalore")
    assert res["stats"]["n_postings"] == 0 and res["brief"]["hiring_outlook"] in ("Favourable", "Competitive", "Hard to fill")
    assert res["brief"]["hiring_outlook_assessable"] is False
    assert "not assessed" in res["brief_markdown"].lower()
    assert "Market data is unavailable" in res["brief"]["summary"]
    assert any("Jobs API call failed" in n for n in res["brief"]["run_notes"])


def test_llm_failure_falls_back_to_computed_brief(mocks, monkeypatch):
    orig = L.structured
    def flaky(schema, messages, attempts=2):
        if schema is BriefDraft: raise RuntimeError("malformed")
        return orig(schema, messages)
    monkeypatch.setattr(L, "structured", flaky)
    res = start(build_graph(), {"configurable": {"thread_id": "t5"}}, "Data Analyst, Bangalore")
    assert res["brief"]["insights"] and "could not produce a valid brief" in res["brief"]["summary"]


def test_salary_disclosure_rate_keeps_outliers_in_disclosure_denominator():
    postings = [
        {"id": str(i), "salary_min": value, "salary_max": value, "salary_is_predicted": "0"}
        for i, value in enumerate([100_000, 110_000, 120_000, 130_000, 10_000_000])
    ]
    result = S.compute_stats(postings, [], "in")["salary"]
    assert result["n_disclosed"] == 5
    assert result["n_used"] == 4
    assert result["pct_disclosed"] == 100.0
    assert result["outliers_dropped"] == 1


def test_dedupe_does_not_collapse_distinct_postings_with_missing_ids():
    postings = [
        {"id": None, "title": "Data Analyst", "company": "A", "location": "Delhi"},
        {"id": "", "title": "Data Engineer", "company": "B", "location": "Delhi"},
        {"id": None, "title": "Data Analyst", "company": "A", "location": "Delhi"},
    ]
    assert len(S.dedupe(postings)) == 2


def test_template_brief_marks_market_outlook_as_not_assessed_without_postings():
    stats = S.compute_stats([], [], "in")
    brief = template_brief({"role": "Data Analyst", "location": "Delhi"}, stats, [], "No postings returned")
    assert brief.hiring_outlook == "Competitive"  # assessment schema requires one of three labels
    assert brief.hiring_outlook_assessable is False
    assert "placeholder" in brief.outlook_reason
    assert not brief.insights


def test_unsupported_country_skips_search_instead_of_defaulting_to_us(mocks, monkeypatch):
    original = L.structured

    def unsupported_country(schema, messages, attempts=2):
        result = original(schema, messages, attempts)
        if schema is ClarityCheck:
            result.request.country = "zz"
        elif schema is SearchPlan:
            result.country = "zz"
        return result

    monkeypatch.setattr(L, "structured", unsupported_country)
    res = start(build_graph(), {"configurable": {"thread_id": "bad-country"}}, "Data Analyst, Somewhere")
    assert res["search_unavailable"] is True
    assert res["stats"]["n_postings"] == 0
    assert any("supported Adzuna country code" in n for n in res["brief"]["run_notes"])
