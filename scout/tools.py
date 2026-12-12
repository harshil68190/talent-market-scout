"""Jobs API exposed as a LangChain tool. Retries 429/5xx/timeouts with exponential backoff."""
import os
import time
import requests
from langchain_core.tools import tool

BASE = "https://api.adzuna.com/v1/api/jobs"
RETRYABLE = {429, 500, 502, 503, 504}


def _adzuna_get(country: str, page: int, params: dict) -> dict:
    last = None
    for attempt in range(4):
        try:
            r = requests.get(f"{BASE}/{country}/search/{page}", params=params, timeout=15)
        except (requests.Timeout, requests.ConnectionError) as e:
            last = e
        else:
            if r.status_code == 200:
                return r.json()
            if r.status_code in RETRYABLE:
                last = RuntimeError(f"HTTP {r.status_code}")
            else:
                raise RuntimeError(f"Adzuna HTTP {r.status_code}: {r.text[:200]}")
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Adzuna request failed after retries: {last}")


@tool
def search_jobs(what: str, where: str = "", country: str = "us", max_days_old: int = 30, pages: int = 2) -> list[dict]:
    """Search real job postings on Adzuna.

    Args:
        what: job title keywords to match in the posting title (one title variant per call).
        where: location (city/state). Empty string searches the whole country.
        country: Adzuna country code, e.g. in, us, gb, au, ca, de.
        max_days_old: only postings created within this many days.
        pages: number of result pages (50 postings each, max 4).
    Returns a list of compact postings (id, title, company, location, created, salary_min/max, salary_is_predicted, description, url).
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        raise RuntimeError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set")
    out = []
    for page in range(1, min(max(pages, 1), 4) + 1):
        params = {"app_id": app_id, "app_key": app_key, "results_per_page": 50,
                  "title_only": what, "max_days_old": max_days_old, "sort_by": "date"}
        if where:
            params["where"] = where
        results = _adzuna_get(country.lower(), page, params).get("results", [])
        for r in results:
            out.append({
                "id": str(r.get("id")), "title": r.get("title", ""),
                "company": (r.get("company") or {}).get("display_name", ""),
                "location": (r.get("location") or {}).get("display_name", ""),
                "created": r.get("created", ""),
                "salary_min": r.get("salary_min"), "salary_max": r.get("salary_max"),
                "salary_is_predicted": str(r.get("salary_is_predicted", "0")),
                "description": (r.get("description") or "")[:600],
                "url": r.get("redirect_url", ""),
            })
        if len(results) < 50:
            break
    return out
