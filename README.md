# FinBase Support Assistant (RAG)
Answers customer questions from FinBase policy PDFs, with sources.

## How it works
PyMuPDF reads the PDFs, text is cleaned, chunked by heading and de-duplicated. Each question is searched by keywords (BM25) and by meaning (Gemini embeddings, saved in index.json by build_index.py). Gemini answers only from the retrieved chunks.

## Run
    python -m venv venv
    venv\Scripts\python -m pip install -r requirements.txt
    copy .env.example .env      (add your Gemini key)
    venv\Scripts\python -m uvicorn app:app

## Deploy on Render
Build: `pip install -r requirements.txt`
Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`
Environment: `GEMINI_API_KEY`, `PYTHON_VERSION=3.11.9`

## Evaluation
`python evaluate.py` (add your real results here)

## Limitations
The index is rebuilt on every start. No login or chat storage. Scanned PDFs are not supported.
