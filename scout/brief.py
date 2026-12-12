"""Assemble briefs while deriving evidence counts and confidence in Python."""
import re

from .schemas import BriefDraft, Insight, MarketBrief, Recommendations
from . import stats as S

MIN_OUTLOOK_POSTINGS = 15


def _skill_matches(statement: str, skills: list[dict]) -> list[dict]:
    """Return exact canonical skills mentioned in a statement (avoid loose substring matches)."""
    found = []
    text = statement.casefold()
    for item in skills:
        name = item["skill"]
        pattern = rf"(?<![a-z0-9]){re.escape(name.casefold())}(?![a-z0-9])"
        if re.search(pattern, text):
            found.append(item)
    return found


def _evidence_for(insight, stats: dict):
    """Return (supporting postings, relevant denominator), ignoring LLM-supplied counts."""
    statement = insight.statement.strip()
    text = statement.casefold()
    n_postings = stats.get("n_postings", 0)

    if insight.category == "skills":
        matches = _skill_matches(statement, stats.get("skills", []))
        # A statement about multiple skills needs a joint co-occurrence calculation; do not
        # pretend the individual skill counts prove that all skills appeared together.
        if len(matches) != 1:
            return None
        return matches[0]["postings"], stats.get("n_analysed", 0)

    if insight.category == "compensation":
        salary = stats.get("salary", {})
        if any(term in text for term in ("disclos", "state pay", "show pay", "report pay")):
            return salary.get("n_disclosed", 0), n_postings
        if any(term in text for term in ("salary", "pay", "compensation", "wage", "median", "p25", "p75")):
            return salary.get("n_used", salary.get("n_disclosed", 0)), n_postings
        return None

    if insight.category == "demand":
        if ("top three employers" in text or "top 3 employers" in text
                or "three largest employers" in text):
            return stats.get("top3_employer_postings", 0), n_postings
        for employer in stats.get("top_employers", []):
            name = employer.get("employer", "")
            if name and name.casefold() in text:
                return employer.get("postings", 0), n_postings
        if any(term in text for term in ("recent", "last 14 days", "past 14 days", "two weeks")):
            return stats.get("n_recent_14d", 0), n_postings
        if any(term in text for term in ("posting", "job", "opening", "employer", "demand", "hiring")):
            return n_postings, n_postings

    # General/other claims are not countable from the current evidence schema.
    return None


def _deterministic_insights(stats: dict) -> list[Insight]:
    """Build a small evidence-backed baseline when the model omits usable insights."""
    n = stats.get("n_postings", 0)
    if not n:
        return []

    result = [Insight(
        statement=f"The search returned {n} relevant job postings.",
        category="demand",
        evidence_count=n,
        confidence=S.confidence_for(n, n),
    )]

    salary = stats.get("salary", {})
    disclosed = salary.get("n_disclosed", 0)
    result.append(Insight(
        statement=(f"{salary.get('pct_disclosed', 0)}% of relevant postings disclose employer-provided pay "
                   f"({disclosed} of {n} postings)."),
        category="compensation",
        evidence_count=disclosed,
        confidence=S.confidence_for(disclosed, n),
    ))

    skills = stats.get("skills", [])
    if skills:
        top = skills[0]
        analysed = stats.get("n_analysed", 0)
        result.append(Insight(
            statement=(f"{top['skill']} was the most frequently extracted skill, appearing in "
                       f"{top['postings']} of {analysed} analysed postings."),
            category="skills",
            evidence_count=top["postings"],
            confidence=S.confidence_for(top["postings"], analysed),
        ))
    return result


def assemble_brief(draft: BriefDraft, stats: dict, req: dict, notes: list[str]) -> MarketBrief:
    """Use model-authored prose only when its evidence can be mapped to computed statistics."""
    insights = []
    categories = set()
    for candidate in draft.insights:
        support = _evidence_for(candidate, stats)
        if support is None:
            continue
        evidence_count, denominator = support
        insights.append(Insight(
            statement=candidate.statement,
            category=candidate.category,
            evidence_count=evidence_count,
            confidence=S.confidence_for(evidence_count, denominator),
        ))
        categories.add(candidate.category)
        if len(insights) >= 6:
            break

    # Ensure the brief still covers the core measurable dimensions if the LLM produced
    # unsupported or unquantifiable statements in those categories.
    for baseline in _deterministic_insights(stats):
        if baseline.category not in categories and len(insights) < 6:
            insights.append(baseline)
            categories.add(baseline.category)

    known = {s["skill"].casefold(): s["skill"] for s in stats.get("skills", [])}
    lead = [known[s.casefold()] for s in draft.lead_skills if s.casefold() in known][:8]
    if not lead:
        lead = [s["skill"] for s in stats.get("skills", [])[:6]]

    n_postings = stats.get("n_postings", 0)
    assessable = n_postings >= MIN_OUTLOOK_POSTINGS
    outlook_reason = draft.outlook_reason
    if not assessable:
        notes = notes + [f"Only {n_postings} relevant postings were available; hiring outlook is directional and should not be treated as a reliable market classification."]
        outlook_reason = (f"Insufficient evidence ({n_postings} relevant postings). "
                          f"Model suggestion: {draft.outlook_reason}")

    return MarketBrief(
        request=req,
        summary=draft.summary,
        insights=insights,
        recommendations=Recommendations(
            job_title=draft.job_title,
            salary_band=S.salary_band(stats),
            top_skills=lead,
        ),
        hiring_outlook=draft.hiring_outlook,
        outlook_reason=outlook_reason,
        hiring_outlook_assessable=assessable,
        run_notes=notes,
        evidence=stats,
    )


def template_brief(req: dict, stats: dict, notes: list[str], why: str) -> MarketBrief:
    """Deterministic fallback when there is no data or the LLM cannot produce a valid draft."""
    n = stats.get("n_postings", 0)
    role, loc = req.get("role", "this role"), req.get("location", "this location")
    if n:
        summary = f"{n} relevant postings found for {role} in {loc}. {why}"
        outlook_reason = ("Not assessed: this fallback does not infer candidate scarcity from posting counts. "
                          "'Competitive' is a schema-required placeholder, not a market conclusion.")
    else:
        reason_is_search_failure = any(term in why.casefold() for term in ("jobs api", "search was not run"))
        if reason_is_search_failure:
            summary = f"Market data is unavailable for {role} in {loc}; no market conclusions can be drawn. {why}"
            outlook_reason = ("Not assessed: the jobs search did not produce a reliable result set. "
                              "'Competitive' is a schema-required placeholder, not a market conclusion.")
        else:
            summary = f"No relevant postings were found for {role} in {loc}; no market conclusions can be drawn. {why}"
            outlook_reason = ("Not assessed: zero relevant postings were found. "
                              "'Competitive' is a schema-required placeholder, not a market conclusion.")
    return MarketBrief(
        request=req,
        summary=summary,
        insights=_deterministic_insights(stats),
        recommendations=Recommendations(
            job_title=role,
            salary_band=S.salary_band(stats),
            top_skills=[s["skill"] for s in stats.get("skills", [])[:6]],
        ),
        hiring_outlook="Competitive",
        outlook_reason=outlook_reason,
        hiring_outlook_assessable=False,
        run_notes=notes + [why],
        evidence=stats,
    )


def to_markdown(b: MarketBrief) -> str:
    r = b.request
    L = [f"# Talent Market Brief: {r.get('role', '')}, {r.get('location', '')}", "", "## Summary", b.summary, "", "## Insights"]
    L += [f"- **[{i.confidence}]** {i.statement} _(based on {i.evidence_count} postings)_" for i in b.insights]
    rec = b.recommendations
    L += ["", "## Recommendations", f"- **Job title:** {rec.job_title}", f"- **Salary band:** {rec.salary_band}",
          f"- **Lead the job description with:** {', '.join(rec.top_skills)}", "",
          "## Hiring outlook"]
    if not b.hiring_outlook_assessable:
        L.append(f"**{b.hiring_outlook} — not assessed**: {b.outlook_reason}")
    else:
        L.append(f"**{b.hiring_outlook}**: {b.outlook_reason}")
    L += ["", "## Run notes"]
    L += [f"- {n}" for n in b.run_notes]
    return "\n".join(L) + "\n"
