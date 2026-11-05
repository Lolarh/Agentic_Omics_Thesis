from langgraph.graph import StateGraph, START, END

from src.state import State
from src.non_deterministic_agent import (
    cluster_node,
    evaluate_node,
    reflection_node,
    final_selection_node,
)


def should_continue(state: State):
    return state["decision"]


builder = StateGraph(State)

builder.add_node("cluster", cluster_node)
builder.add_node("evaluate", evaluate_node)
builder.add_node("reflection", reflection_node)
builder.add_node("final_selection", final_selection_node)

builder.add_edge(START, "cluster")
builder.add_edge("cluster", "evaluate")
builder.add_edge("evaluate", "reflection")

builder.add_conditional_edges(
    "reflection",
    should_continue,
    {
        "continue": "cluster",
        "stop": "final_selection",
    },
)

builder.add_edge("final_selection", END)

graph = builder.compile()
