from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes as N
from .state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    for name in ("assess_request", "clarify", "plan_search", "approve_plan", "fetch_postings",
                 "broaden", "analyse_batch", "compute_stats", "write_brief"):
        g.add_node(name, getattr(N, name))
    g.add_edge(START, "assess_request")
    g.add_conditional_edges("assess_request", N.route_after_assess, ["clarify", "plan_search"])   # decision 1
    g.add_edge("clarify", "assess_request")            # re-check after answers (capped by MAX_CLARIFY_ROUNDS)
    g.add_edge("plan_search", "approve_plan")
    g.add_edge("approve_plan", "fetch_postings")
    g.add_conditional_edges("fetch_postings", N.route_after_fetch, ["broaden", "analyse_batch", "compute_stats"])  # decision 2 (+Send fan-out)
    g.add_edge("broaden", "fetch_postings")
    g.add_edge("analyse_batch", "compute_stats")
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
