from typing import Literal
from langgraph.graph import END, START, StateGraph
from agent.nodes import (
    critic_node,
    planner_node,
    python_node,
    rag_node,
    sql_node,
    synthesizer_node,
)
from agent.state import AnalystState


def route_after_critic(state: AnalystState) -> Literal["synthesizer", "__end__"]:
    verdict = state.get("critic_verdict") or {}
    if verdict.get("is_verified") or state.get("retry_count", 0) >= 2:
        return END
    return "synthesizer"


workflow = StateGraph(AnalystState)

workflow.add_node("planner", planner_node)
workflow.add_node("sql", sql_node)
workflow.add_node("rag", rag_node)
workflow.add_node("python", python_node)
workflow.add_node("synthesizer", synthesizer_node)
workflow.add_node("critic", critic_node)

workflow.add_edge(START, "planner")
workflow.add_edge("planner", "sql")
workflow.add_edge("sql", "rag")
workflow.add_edge("rag", "python")
workflow.add_edge("python", "synthesizer")
workflow.add_edge("synthesizer", "critic")
workflow.add_conditional_edges("critic", route_after_critic, {"synthesizer": "synthesizer", END: END})

app = workflow.compile()