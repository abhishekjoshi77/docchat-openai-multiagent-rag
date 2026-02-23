from __future__ import annotations

from langchain_openai import ChatOpenAI

from .. import settings


class RelevanceChecker:
    def __init__(self) -> None:
        self.model = ChatOpenAI(
            model=settings.MODEL_RELEVANCE,
            temperature=0,
            timeout=45,
            max_retries=1,
        )

    def check(self, question: str, retriever) -> str:
        docs = retriever.invoke(question)
        if not docs:
            return "NO_MATCH"

        context = "\n\n".join(d.page_content for d in docs[: settings.RELEVANCE_TOP_K])
        prompt = (
            "Classify how well the context can answer the question.\n"
            "Return exactly one label: CAN_ANSWER, PARTIAL, or NO_MATCH.\n\n"
            f"Question:\n{question}\n\nContext:\n{context}"
        )
        try:
            result = self.model.invoke(prompt).content.strip().upper()
        except Exception:
            return "NO_MATCH"

        if result not in {"CAN_ANSWER", "PARTIAL", "NO_MATCH"}:
            return "NO_MATCH"
        return result
