# 📚 Multi-PDF RAG Chatbot (Gemini)

Upload several PDFs, ask questions, and get answers grounded in the documents with file + page citations.

**Stack:** Python · LangChain · Gemini (embeddings + chat) · Chroma (vector DB) · Streamlit · OCRmyPDF (for scanned PDFs)

## How it works
1. **Indexing:** PDFs → OCR if scanned → text → 1500-char chunks (200 overlap) → Gemini embeddings → Chroma
2. **Querying:** question → top-5 similar chunks → prompt + chat history → Gemini → answer + sources

## Setup (Mac)
```bash
cd pdf-chatbot
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env        # then paste your GOOGLE_API_KEY into .env
brew install ocrmypdf       # optional, only needed for scanned PDFs
streamlit run app.py
```

## Features
- Multi-PDF upload with progress bar
- Free-tier friendly: batched embeddings, pacing, retry on 429
- "Max pages per PDF" setting for quick tests
- Automatic OCR for scanned PDFs (cached in `data/ocr/`)
- Optional upload of PDFs to a GitHub repo
- Source citations (file + page) for every answer

## Files
| File | Role |
|---|---|
| `rag.py` | Load, OCR, chunk, embed, store, retrieve, answer |
| `app.py` | Streamlit UI |
| `github_utils.py` | Upload a file to GitHub via the REST API |
| `.env` | Secrets (never committed) |
