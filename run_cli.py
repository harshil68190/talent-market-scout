"""CLI runner: handles the interrupt/resume loop and writes brief.json, brief.md, questions.json."""
import argparse, json, uuid
from pathlib import Path
from langgraph.types import Command
from scout.graph import build_graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--approve-plan", action="store_true", help="enable the 2nd pause (approve/edit the search plan)")
    ap.add_argument("--out", help="directory to write brief.json / brief.md / questions.json")
    a = ap.parse_args()
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}   # same thread_id = resume the same paused run
    res = graph.invoke({"raw_request": a.request, "approve_plan": a.approve_plan, "postings": [], "retry_count": 0, "clarify_rounds": 0}, cfg)
    while res.get("__interrupt__"):
        p = res["__interrupt__"][0].value
        if p["type"] == "clarify":
            print("\nThe agent needs a bit more information:")
            resume = [input(f"  {q}\n  > ") for q in p["questions"]]
        else:
            print("\nProposed search plan:\n" + json.dumps(p["plan"], indent=2))
            raw = input("Press Enter to approve, or paste an edited plan as JSON: ").strip()
            resume = {"plan": json.loads(raw)} if raw else {"approved": True}
        res = graph.invoke(Command(resume=resume), cfg)
    print("\n" + res["brief_markdown"])
    if a.out:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(json.dumps(res["brief"], indent=2))
        (out / "brief.md").write_text(res["brief_markdown"])
        (out / "questions.json").write_text(json.dumps(res.get("qa", []), indent=2))
        print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
