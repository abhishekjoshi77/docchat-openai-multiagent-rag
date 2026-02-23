# DocChat (OpenAI Version)

Multi-agent RAG app for document Q&A with:
- Hybrid retrieval (BM25 + embeddings)
- Relevance gating
- Research answer generation
- Verification and re-research loop
- Gradio UI

## 1) Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set your key in `.env`:

```env
OPENAI_API_KEY=...
```

## 2) Run

```bash
python app.py
```

Open `http://127.0.0.1:5000`.

## Notes

- Supported upload formats: `.pdf`, `.docx`, `.txt`, `.md`
- Parsed chunks are cached in `docchat/cache/`
- Use Python `3.11` or `3.12` for best compatibility with this stack
