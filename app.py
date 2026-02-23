from __future__ import annotations

import hashlib
import os
from typing import List

import gradio as gr
from dotenv import load_dotenv

from docchat.file_handler import DocumentProcessor
from docchat.retriever.builder import RetrieverBuilder
from docchat.workflow import AgentWorkflow

load_dotenv()

processor = DocumentProcessor()
retriever_builder = RetrieverBuilder()
workflow = AgentWorkflow()
RETRIEVER_CACHE = {}


def _validate_openai_key() -> None:
    key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY is missing in .env")
    if key.startswith("your_") or key == "your_openai_api_key_here":
        raise RuntimeError("OPENAI_API_KEY is still set to placeholder value")


def _get_file_hashes(uploaded_files: List) -> frozenset:
    hashes = set()
    for file in uploaded_files or []:
        with open(file.name, "rb") as f:
            hashes.add(hashlib.sha256(f.read()).hexdigest())
    return frozenset(hashes)


def run_docchat(uploaded_files, question_text, state):
    try:
        _validate_openai_key()
        if not uploaded_files:
            return "Please upload at least one document.", "", state
        if not question_text or not question_text.strip():
            return "Please enter a question.", "", state

        current_hashes = _get_file_hashes(uploaded_files)
        cache_key = tuple(sorted(current_hashes))
        if cache_key not in RETRIEVER_CACHE:
            chunks = processor.process(uploaded_files)
            retriever = retriever_builder.build_hybrid_retriever(chunks)
            RETRIEVER_CACHE[cache_key] = retriever

        state.update({"file_hashes": current_hashes})
        result = workflow.full_pipeline(
            question=question_text.strip(),
            retriever=RETRIEVER_CACHE[cache_key],
        )
        return result["answer"], result["verification_report"], state
    except Exception as exc:
        return (
            f"Error: {type(exc).__name__}: {exc}",
            "Verification skipped due to runtime error.",
            state,
        )


css = """
#title {text-align: center; margin-bottom: 0.4rem;}
#subtitle {text-align: center; opacity: 0.8; margin-top: 0;}
"""

with gr.Blocks(theme=gr.themes.Citrus(), title="DocChat", css=css) as demo:
    gr.Markdown("## DocChat (OpenAI + LangGraph + Hybrid RAG)", elem_id="title")
    gr.Markdown("Upload document(s), ask a question, and get a verified answer.", elem_id="subtitle")

    session_state = gr.State({"file_hashes": frozenset()})

    files = gr.Files(label="Upload files (.pdf, .docx, .txt, .md)")
    question = gr.Textbox(label="Question", lines=3, placeholder="Ask something grounded in uploaded docs...")

    submit = gr.Button("Submit")

    answer = gr.Textbox(label="Answer", lines=8, interactive=False)
    verification = gr.Textbox(label="Verification report", lines=8, interactive=False)

    submit.click(
        fn=run_docchat,
        inputs=[files, question, session_state],
        outputs=[answer, verification, session_state],
        queue=False,
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=5000, share=False)
