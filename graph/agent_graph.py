"""
LangGraph Agent Graph
---------------------
Connects all agents into the system workflow.
"""

import logging
from typing import Any, List, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.analyst import analyst_agent
from agents.memory import memory_agent
from agents.orchestrator import orchestrator_agent
from agents.retriever import retriever_agent
from agents.verifier import verifier_agent

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    query: str
    session_id: str
    plan: dict
    retrieved_docs: List[dict]
    retrieval_scores: List[float]
    draft_answer: str
    final_answer: str
    grounding_score: float
    flagged: bool
    trace: List[str]
    conversation_history: List[dict]


def build_graph() -> Any:
    graph = StateGraph(AgentState)

    graph.add_node("memory", memory_agent)
    graph.add_node("orchestrator", orchestrator_agent)
    graph.add_node("retriever", retriever_agent)
    graph.add_node("analyst", analyst_agent)
    graph.add_node("verifier", verifier_agent)

    graph.add_edge(START, "memory")
    graph.add_edge("memory", "orchestrator")
    graph.add_edge("orchestrator", "retriever")
    graph.add_edge("retriever", "analyst")
    graph.add_edge("analyst", "verifier")
    graph.add_edge("verifier", END)

    return graph.compile()


try:
    app = build_graph()
except Exception as exc:
    logger.error("Failed to compile agent graph: %s", exc)
    raise
