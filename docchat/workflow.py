from __future__ import annotations

from typing import Any, Dict, TypedDict

from langgraph.graph import END, StateGraph

from . import settings
from .agents.relevance_checker import RelevanceChecker
from .agents.research_agent import ResearchAgent
from .agents.verification_agent import VerificationAgent


class AgentState(TypedDict, total=False):
    question: str
    retriever: Any
    relevance: str
    documents: list
    draft_answer: str
    final_answer: str
    verification: Dict[str, Any]
    loops: int


class AgentWorkflow:
    def __init__(self) -> None:
        self.relevance_checker = RelevanceChecker()
        self.research_agent = ResearchAgent()
        self.verification_agent = VerificationAgent()
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("check_relevance", self._check_relevance_step)
        workflow.add_node("research", self._research_step)
        workflow.add_node("verify", self._verification_step)

        workflow.set_entry_point("check_relevance")
        workflow.add_conditional_edges(
            "check_relevance",
            self._decide_after_relevance_check,
            {"relevant": "research", "irrelevant": END},
        )
        workflow.add_edge("research", "verify")
        workflow.add_conditional_edges(
            "verify", self._decide_next_step, {"re_research": "research", "end": END}
        )
        return workflow.compile()

    def _check_relevance_step(self, state: AgentState) -> AgentState:
        relevance = self.relevance_checker.check(state["question"], state["retriever"])
        docs = state["retriever"].invoke(state["question"])
        return {**state, "relevance": relevance, "documents": docs}

    @staticmethod
    def _decide_after_relevance_check(state: AgentState) -> str:
        return "relevant" if state.get("relevance") in {"CAN_ANSWER", "PARTIAL"} else "irrelevant"

    def _research_step(self, state: AgentState) -> AgentState:
        result = self.research_agent.generate_answer(state["question"], state.get("documents", []))
        return {**state, "draft_answer": result["draft_answer"]}

    def _verification_step(self, state: AgentState) -> AgentState:
        verification = self.verification_agent.verify(
            answer=state.get("draft_answer", ""),
            question=state["question"],
            documents=state.get("documents", []),
        )
        return {**state, "verification": verification, "loops": state.get("loops", 0) + 1}

    def _decide_next_step(self, state: AgentState) -> str:
        v = state.get("verification", {})
        supported = v.get("Supported") == "YES"
        relevant = v.get("Relevant") == "YES"
        has_issues = bool(v.get("Unsupported Claims") or v.get("Contradictions"))
        maxed = state.get("loops", 0) >= settings.MAX_VERIFICATION_LOOPS

        if supported and relevant and not has_issues:
            return "end"
        if maxed:
            return "end"
        return "re_research"

    def full_pipeline(self, question: str, retriever):
        initial: AgentState = {"question": question, "retriever": retriever, "loops": 0}
        final_state = self.graph.invoke(initial)

        if final_state.get("relevance") == "NO_MATCH":
            return {
                "answer": "I cannot answer this from the uploaded document(s). Please ask a question grounded in them.",
                "verification_report": "Supported: NO\nRelevant: NO\nAdditional Details: Query is out of scope.",
            }

        report = self.verification_agent.format_verification_report(final_state.get("verification", {}))
        return {
            "answer": final_state.get("draft_answer", "I could not generate an answer."),
            "verification_report": report,
        }
