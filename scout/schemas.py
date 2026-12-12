"""Pydantic models used for structured LLM output and for the final brief."""
from typing import Literal
from pydantic import BaseModel, Field


class ParsedRequest(BaseModel):
    role: str = Field("", description="Job title/role, e.g. 'Data Analyst'")
    location: str = Field("", description="City/state/country as the user meant it")
    country: str = Field("", description="Lowercase Adzuna country code: in, us, gb, au, ca, de, fr, nl, sg, nz, br, pl, za, mx, it, es, at, ch. Empty if unknown")
    seniority: str = ""
    work_mode: str = Field("", description="remote / on-site / hybrid or empty")
    currency: str = Field("", description="ISO currency if the user asked for one")


class ClarityCheck(BaseModel):
    is_clear: bool = Field(description="True if role and location are specific enough to search")
    questions: list[str] = Field(default_factory=list, description="1-3 targeted questions if not clear")
    request: ParsedRequest
    assumptions: list[str] = Field(default_factory=list, description="Assumptions made while parsing")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="3-5 job title variants to search")
    where: str = Field("", description="Location string for the jobs API (empty = whole country)")
    country: str = Field(description="Adzuna country code")
    max_days_old: int = 30
    target_postings: int = 100
    rationale: str = ""


class PostingExtraction(BaseModel):
    id: str
    skills: list[str] = Field(default_factory=list, description="Distinct technical/professional skills or tools named in the posting (max 12)")


class BatchExtraction(BaseModel):
    items: list[PostingExtraction]


class InsightDraft(BaseModel):
    statement: str
    category: Literal["demand", "compensation", "skills", "other"]
    evidence_count: int = Field(description="Advisory only; the application independently derives the final evidence count from computed statistics")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[InsightDraft] = Field(description="3-6 findings, each backed by the stats")
    job_title: str = Field(description="Recommended job title for the ad")
    lead_skills: list[str] = Field(description="Skills to lead the job description with, chosen from stats.skills")
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line justification")


class Insight(BaseModel):
    statement: str
    category: str
    evidence_count: int
    confidence: Literal["High", "Medium", "Low"]


class Recommendations(BaseModel):
    job_title: str
    salary_band: str
    top_skills: list[str]


class MarketBrief(BaseModel):
    request: dict
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str
    hiring_outlook_assessable: bool = Field(default=True, description="False when the posting sample is too small or the outlook could not be assessed")
    run_notes: list[str]
    evidence: dict = Field(default_factory=dict, description="Computed stats every number traces back to")
