from __future__ import annotations

from langchain_openai import ChatOpenAI

from .. import settings


class ResearchAgent:
    def __init__(self) -> None:
        self.model = ChatOpenAI(
            model=settings.MODEL_RESEARCH,
            temperature=0.2,
            timeout=60,
            max_retries=1,
        )

    @staticmethod
    def generate_prompt(question: str, context: str) -> str:
        return (
            "You are a factual document QA assistant.\n"
            "Answer only from the provided context.\n"
            "If the answer is not in context, say you cannot find it.\n"
            "Be specific and concise.\n\n"
            f"Question:\n{question}\n\n"
            f"Context:\n{context}\n\n"
            "Answer:"
        )

    def generate_answer(self, question: str, documents: list):
        context = "\n\n".join(doc.page_content for doc in documents)
        prompt = self.generate_prompt(question, context)
        try:
            answer = (self.model.invoke(prompt).content or "").strip()
        except Exception:
            answer = "I cannot answer this question right now due to a model error."

        if not answer:
            answer = "I cannot answer this question based on the provided documents."

        return {"draft_answer": answer, "context_used": context}
