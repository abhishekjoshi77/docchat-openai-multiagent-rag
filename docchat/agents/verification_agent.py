from __future__ import annotations

from typing import Dict

from langchain_openai import ChatOpenAI

from .. import settings


class VerificationAgent:
    def __init__(self) -> None:
        self.model = ChatOpenAI(
            model=settings.MODEL_VERIFY,
            temperature=0,
            timeout=45,
            max_retries=1,
        )

    @staticmethod
    def generate_prompt(answer: str, question: str, context: str) -> str:
        return (
            "Verify if answer is supported by context for the question.\n"
            "Reply in this exact format:\n"
            "Supported: YES/NO\n"
            "Unsupported Claims: [item1, item2]\n"
            "Contradictions: [item1, item2]\n"
            "Relevant: YES/NO\n"
            "Additional Details: [text]\n\n"
            f"Question: {question}\n"
            f"Answer: {answer}\n\n"
            f"Context:\n{context}"
        )

    def verify(self, answer: str, question: str, documents: list) -> Dict:
        context = "\n\n".join(doc.page_content for doc in documents)
        prompt = self.generate_prompt(answer, question, context)
        try:
            raw = (self.model.invoke(prompt).content or "").strip()
        except Exception:
            raw = "Supported: NO\nUnsupported Claims: []\nContradictions: []\nRelevant: NO\nAdditional Details: model error"

        parsed = self.parse_verification_response(raw)
        parsed["raw"] = raw
        return parsed

    @staticmethod
    def parse_verification_response(response_text: str) -> Dict:
        fields = {
            "Supported": "NO",
            "Unsupported Claims": [],
            "Contradictions": [],
            "Relevant": "NO",
            "Additional Details": "",
        }
        for line in response_text.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            key = k.strip().title()
            val = v.strip()
            if key in {"Unsupported Claims", "Contradictions"}:
                if val.startswith("[") and val.endswith("]"):
                    items = [x.strip().strip('"\'') for x in val[1:-1].split(",") if x.strip()]
                    fields[key] = items
            elif key in {"Supported", "Relevant"}:
                fields[key] = "YES" if "YES" in val.upper() else "NO"
            elif key == "Additional Details":
                fields[key] = val
        return fields

    @staticmethod
    def format_verification_report(v: Dict) -> str:
        unsupported = ", ".join(v.get("Unsupported Claims", [])) or "None"
        contradictions = ", ".join(v.get("Contradictions", [])) or "None"
        details = v.get("Additional Details", "") or "None"
        return (
            f"Supported: {v.get('Supported', 'NO')}\n"
            f"Unsupported Claims: {unsupported}\n"
            f"Contradictions: {contradictions}\n"
            f"Relevant: {v.get('Relevant', 'NO')}\n"
            f"Additional Details: {details}"
        )
