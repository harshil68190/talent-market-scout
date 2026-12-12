"""All numbers are computed here in plain Python so every figure in the brief traces back to real postings."""
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher

CURRENCY = {"in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "de": "EUR", "fr": "EUR", "nl": "EUR",
            "it": "EUR", "es": "EUR", "at": "EUR", "sg": "SGD", "nz": "NZD", "br": "BRL", "pl": "PLN", "za": "ZAR",
            "mx": "MXN", "ch": "CHF"}
ALIASES = {"postgres": "PostgreSQL", "postgresql": "PostgreSQL", "js": "JavaScript", "javascript": "JavaScript",
           "ts": "TypeScript", "ml": "Machine Learning", "machine learning": "Machine Learning",
           "powerbi": "Power BI", "power bi": "Power BI", "ms excel": "Excel", "microsoft excel": "Excel",
           "excel": "Excel", "mysql": "MySQL", "my sql": "MySQL", "k8s": "Kubernetes", "gcp": "Google Cloud",
           "google cloud platform": "Google Cloud", "amazon web services": "AWS", "scikit learn": "scikit-learn",
           "sklearn": "scikit-learn", "tf": "TensorFlow", "nodejs": "Node.js", "node js": "Node.js",
           "reactjs": "React", "react js": "React", "ms sql server": "SQL Server", "mssql": "SQL Server"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).strip()


def dedupe(postings: list[dict]) -> list[dict]:
    """Remove duplicate postings without treating missing IDs as one shared ID."""
    seen, out = set(), []
    for p in postings:
        keys = {("tcl", _norm(p.get("title", "")), _norm(p.get("company", "")), _norm(p.get("location", "")))}
        posting_id = p.get("id")
        if posting_id not in (None, ""):
            keys.add(("id", str(posting_id)))
        if keys & seen:
            continue
        seen |= keys
        out.append(p)
    return out


def is_relevant(title: str, variants: list[str]) -> bool:
    t = _norm(title)
    toks = set(t.split())
    for v in variants:
        nv = _norm(v)
        if nv and (all(w in toks for w in nv.split()) or SequenceMatcher(None, nv, t).ratio() >= 0.75):
            return True
    return False


def canon_skill(s: str) -> str:
    key = re.sub(r"[^a-z0-9+#. ]", "", s.lower()).strip()
    return ALIASES.get(key, s.strip())


def annual_pay(p: dict):
    """Employer-disclosed pay as an annual midpoint; None if undisclosed or predicted by Adzuna."""
    if str(p.get("salary_is_predicted", "0")).strip().lower() in {"1", "true", "yes"}:
        return None
    vals = []
    for raw in (p.get("salary_min"), p.get("salary_max")):
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value > 0 and value < float("inf"):
            vals.append(value)
    if not vals:
        return None
    mid = sum(vals) / len(vals)
    return mid * 2080 if mid < 500 else mid  # values <500 are treated as hourly rates


def _quartiles(v):
    v = sorted(v)
    if len(v) == 1:
        return v[0], v[0], v[0]
    q = statistics.quantiles(v, n=4, method="inclusive")
    return q[0], q[1], q[2]


def compute_stats(postings: list[dict], extractions: list[dict], country: str) -> dict:
    n = len(postings)
    now = datetime.now(timezone.utc)
    ages = []
    for p in postings:
        try:
            created = datetime.fromisoformat(str(p["created"]).replace("Z", "+00:00"))
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            ages.append(max((now - created).days, 0))
        except (KeyError, TypeError, ValueError):
            pass

    emp = Counter(p.get("company", "") for p in postings if p.get("company"))

    # Keep disclosure coverage separate from the filtered sample used for salary statistics.
    disclosed_pays = [x for x in (annual_pay(p) for p in postings) if x is not None]
    pays = list(disclosed_pays)
    dropped = 0
    if len(pays) >= 5:
        med = statistics.median(pays)
        kept = [x for x in pays if med / 10 <= x <= med * 10]
        dropped, pays = len(pays) - len(kept), kept
    salary = {
        "currency": CURRENCY.get(country, "local currency"),
        "period": "annual",
        "n_disclosed": len(disclosed_pays),
        "n_used": len(pays),
        "pct_disclosed": round(100 * len(disclosed_pays) / n, 1) if n else 0.0,
        "outliers_dropped": dropped,
    }
    if pays:
        p25, p50, p75 = _quartiles(pays)
        salary.update(p25=round(p25), median=round(p50), p75=round(p75))

    # Skills are counted once per posting, after aliases are canonicalised.
    by_id: dict[str, set] = {}
    display: dict[str, str] = {}
    for e in extractions:
        posting_id = str(e.get("id", ""))
        if not posting_id:
            continue
        for skill in e.get("skills", []):
            canonical = canon_skill(skill)
            if canonical:
                display.setdefault(canonical.lower(), canonical)
                by_id.setdefault(posting_id, set()).add(canonical.lower())
    analysed = {str(e.get("id", "")) for e in extractions if e.get("id") not in (None, "")}
    counts = Counter(skill for skills_for_posting in by_id.values() for skill in skills_for_posting)
    n_analysed = len(analysed)
    skills = [
        {"skill": display[key], "postings": count, "pct": round(100 * count / n_analysed, 1)}
        for key, count in counts.most_common(15)
    ] if n_analysed else []

    recent_14d = sum(age <= 14 for age in ages)
    top3_employer_postings = sum(count for _, count in emp.most_common(3))
    return {
        "n_postings": n,
        "n_analysed": n_analysed,
        "median_age_days": statistics.median(ages) if ages else None,
        "n_recent_14d": recent_14d,
        "pct_last_14d": round(100 * recent_14d / len(ages), 1) if ages else None,
        "top_employers": [{"employer": name, "postings": count} for name, count in emp.most_common(8)],
        "top3_employer_postings": top3_employer_postings,
        "top3_employer_share_pct": round(100 * top3_employer_postings / n, 1) if n else 0.0,
        "salary": salary,
        "skills": skills,
    }


def confidence_for(n_support: int, n_total: int) -> str:
    """High: >=30 postings AND >=30% of analysed. Medium: >=10 postings. Low: otherwise."""
    if n_total <= 0 or n_support <= 0:
        return "Low"
    if n_support >= 30 and n_support / n_total >= 0.30:
        return "High"
    return "Medium" if n_support >= 10 else "Low"


def salary_band(stats: dict) -> str:
    s = stats["salary"]
    used = s.get("n_used", s["n_disclosed"])
    if used < 5:
        return (f"Insufficient disclosed pay data ({s['n_disclosed']} postings state pay; "
                f"{used} retained after outlier filtering)")
    suffix = f"; {s['outliers_dropped']} outlier(s) excluded" if s.get("outliers_dropped") else ""
    return (f"{s['currency']} {s['p25']:,}-{s['p75']:,} per year "
            f"(median {s['median']:,}; n={used}{suffix})")
