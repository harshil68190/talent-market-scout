"""Focused regression tests for calculations and brief evidence that need no API/LLM keys."""
from scout.brief import assemble_brief, template_brief
from scout.schemas import BriefDraft, InsightDraft
from scout.stats import compute_stats, dedupe


def test_salary_disclosure_rate_is_not_reduced_by_outlier_filtering():
    values = [100_000, 110_000, 120_000, 130_000, 10_000_000]
    postings = [
        {"id": str(i), "salary_min": value, "salary_max": value, "salary_is_predicted": "0"}
        for i, value in enumerate(values)
    ]
    salary = compute_stats(postings, [], "in")["salary"]
    assert salary["n_disclosed"] == 5
    assert salary["n_used"] == 4
    assert salary["pct_disclosed"] == 100.0
    assert salary["outliers_dropped"] == 1


def test_dedupe_handles_missing_posting_ids():
    postings = [
        {"id": None, "title": "Data Analyst", "company": "A", "location": "Delhi"},
        {"id": "", "title": "Data Engineer", "company": "B", "location": "Delhi"},
        {"id": None, "title": "Data Analyst", "company": "A", "location": "Delhi"},
    ]
    assert len(dedupe(postings)) == 2


def test_llm_evidence_count_is_replaced_with_computed_skill_count():
    postings, extractions = [], []
    for i in range(40):
        postings.append({"id": str(i), "title": "Analyst", "company": f"Co{i % 4}", "location": "Delhi"})
        extractions.append({"id": str(i), "skills": ["SQL", "Postgres"] if i < 12 else ["PostgreSQL"]})
    stats = compute_stats(postings, extractions, "in")
    draft = BriefDraft(
        summary="Summary.",
        insights=[InsightDraft(statement="SQL is frequently requested.", category="skills", evidence_count=999)],
        job_title="Data Analyst",
        lead_skills=["PostgreSQL"],
        hiring_outlook="Competitive",
        outlook_reason="Several employers are hiring.",
    )
    brief = assemble_brief(draft, stats, {"role": "Data Analyst", "location": "Delhi"}, [])
    sql_insight = next(item for item in brief.insights if item.statement.startswith("SQL"))
    assert sql_insight.evidence_count == 12
    assert sql_insight.confidence == "Medium"


def test_no_data_fallback_does_not_claim_an_assessable_hiring_outlook():
    stats = compute_stats([], [], "in")
    brief = template_brief({"role": "Engineer", "location": "Delhi"}, stats, [], "No postings found")
    assert brief.hiring_outlook == "Competitive"  # required enum placeholder only
    assert brief.hiring_outlook_assessable is False
    assert "placeholder" in brief.outlook_reason
    assert brief.insights == []
