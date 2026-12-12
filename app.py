"""Minimal Streamlit UI that handles both pauses. Run: streamlit run app.py"""
import json, uuid
import streamlit as st
from langgraph.types import Command
from scout.graph import build_graph

st.set_page_config(page_title="Talent Market Scout")
st.title("Talent Market Scout")


@st.cache_resource
def get_graph():
    return build_graph()   # one MemorySaver shared across reruns so paused threads can resume


g = get_graph()
ss = st.session_state
ss.setdefault("thread", str(uuid.uuid4())); ss.setdefault("res", None)
cfg = {"configurable": {"thread_id": ss.thread}}


def run(inp):
    with st.spinner("Working..."):
        ss.res = g.invoke(inp, cfg)
    st.rerun()


if ss.res is None:
    req = st.text_input("Hiring request", placeholder="Data Analyst, Bangalore")
    ap = st.checkbox("Let me approve the search plan before fetching")
    if st.button("Run", disabled=not req):
        run({"raw_request": req, "approve_plan": ap, "postings": [], "retry_count": 0, "clarify_rounds": 0})
elif ss.res.get("__interrupt__"):
    p = ss.res["__interrupt__"][0].value
    with st.form("pause"):
        if p["type"] == "clarify":
            st.info("The agent needs a bit more information")
            answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(p["questions"])]
        else:
            st.info("Review the search plan (edit the JSON if you like)")
            edited = st.text_area("Plan", json.dumps(p["plan"], indent=2), height=260)
        if st.form_submit_button("Continue"):
            if p["type"] == "clarify":
                run(Command(resume=answers))
            else:
                try:
                    plan = json.loads(edited)
                    run(Command(resume={"approved": True} if plan == p["plan"] else {"plan": plan}))
                except json.JSONDecodeError:
                    st.error("Invalid JSON")
else:
    st.markdown(ss.res["brief_markdown"])
    st.download_button("Download JSON", json.dumps(ss.res["brief"], indent=2), "brief.json")
    if st.button("New request"):
        ss.res, ss.thread = None, str(uuid.uuid4()); st.rerun()
