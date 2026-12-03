import shutil
import subprocess
from pypdf import PdfReader
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"  # swap for a newer Gemini Flash model if available
DATA_DIR = Path("data")
DB_DIR = "chroma_db"

PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant answering questions about the user's PDF documents.
Use ONLY the context below. If the answer is not in the context, say
"I couldn't find that in the documents.You may do simple calculations from values in the context (e.g. age from a date of birth and an admission or report date)."

Chat history:
{history}

Context:
{context}

Question: {question}
Answer:"""
)

PROMPT_ANALYZE = ChatPromptTemplate.from_template(
    """You are an analytical assistant helping a user understand their documents.

Rules:
1. Facts about the documents (values, names, dates, quotes) must come ONLY from the context below.
   Mention the file and page for each fact, like [file p.N].
2. You MAY use general knowledge to explain, interpret, compare, and reason about those facts.
   Put that part under the heading "General knowledge (not from your documents)".
3. If the answer needs data the documents do not contain, say what is missing.
4. For medical or lab documents: list the relevant values with units, compare them with any
   reference ranges printed in the document, flag values that are high or low, and explain what
   such results are commonly associated with. Use wording like "can be associated with" or
   "may suggest". Do NOT state a definite diagnosis and do NOT suggest medicines or doses.
   Mention questions the user could ask their doctor, and say clearly if a value looks urgent.
5. End medical answers with: "This is educational information, not a diagnosis. Please consult a doctor."

Chat history:
{history}

Context:
{context}

Question: {question}
Answer:"""
)

def _embeddings():
    return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)


def save_uploads(files):
    """Save Streamlit UploadedFile objects to ./data and return their paths."""
    DATA_DIR.mkdir(exist_ok=True)
    paths = []
    for f in files:
        p = DATA_DIR / Path(f.name).name
        p.write_bytes(f.getvalue())
        paths.append(p)
    return paths

def needs_ocr(path, sample=5, min_chars=50):
    """True if sampled pages hold almost no text, which means a scanned PDF."""
    reader = PdfReader(str(path))
    total_pages = len(reader.pages)
    if total_pages == 0:
        return False
    n = min(sample, total_pages)
    idx = [int(i * total_pages / n) for i in range(n)]  # pages spread across the file
    chars = sum(len((reader.pages[i].extract_text() or "").strip()) for i in idx)
    return chars / n < min_chars


def ocr_pdf(path, max_pages=None, lang="eng"):
    """Run OCRmyPDF and return the path of the searchable copy."""
    if shutil.which("ocrmypdf") is None:
        raise RuntimeError("OCR needs ocrmypdf. Install it with: brew install ocrmypdf")

    total_pages = len(PdfReader(str(path)).pages)
    n = min(max_pages, total_pages) if max_pages else total_pages

    out_dir = DATA_DIR / "ocr"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{path.stem}_ocr{n}.pdf"
    if out.exists():  # reuse earlier OCR result, because OCR is slow
        return out

    cmd = ["ocrmypdf", "--skip-text", "--output-type", "pdf", "-l", lang, "--pages", f"1-{n}"]
    cmd += [str(path), str(out)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"OCR failed for {path.name}: {e.stderr[-300:]}")
    return out

def load_and_split(paths, max_pages=None):
    docs = []
    for p in paths:
        read_path = ocr_pdf(p, max_pages) if needs_ocr(p) else p
        pages = PyPDFLoader(str(read_path)).load()
        if max_pages:
            pages = pages[:max_pages]
        for pg in pages:
            pg.metadata["source"] = p.name  # keep the ORIGINAL file name for citations
            pg.metadata["pdf_path"] = str(read_path)  # file to draw highlights on
        docs.extend(pages)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    return [c for c in chunks if c.page_content.strip()]

def build_vectorstore(chunks, progress=None, batch_size=90):
    """Embed in batches, staying under the free-tier limit of 100 requests/min."""
    if Path(DB_DIR).exists():
        try:
            Chroma(persist_directory=DB_DIR, embedding_function=_embeddings()).delete_collection()
        except Exception:
            pass
    vs = Chroma(persist_directory=DB_DIR, embedding_function=_embeddings())
    total = len(chunks)
    for i in range(0, total, batch_size):
        started = time.time()
        batch = chunks[i : i + batch_size]
        for attempt in range(5):
            try:
                vs.add_documents(batch)
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    time.sleep(60)  # rate limited: wait a minute, then retry
                else:
                    raise
        else:
            raise RuntimeError("Still rate-limited after 5 retries. Try again later.")
        done = min(i + batch_size, total)
        if progress:
            progress(done / total)
        if done < total:
            time.sleep(max(0, 61 - (time.time() - started)))  # pace to ~1 batch/minute
    return vs


def load_vectorstore():
    if not Path(DB_DIR).exists():
        return None
    return Chroma(persist_directory=DB_DIR, embedding_function=_embeddings())


def answer(vs, question, history="", k=5, mode="strict"):
    if mode == "analyze":
        k = max(k, 8)  # more context helps with broader questions
    docs = vs.as_retriever(search_kwargs={"k": k}).invoke(question)
    context = "\n\n".join(
        f"[{d.metadata.get('source')} p.{d.metadata.get('page', 0) + 1}]\n{d.page_content}"
        for d in docs
    )
    prompt = PROMPT_ANALYZE if mode == "analyze" else PROMPT
    llm = ChatGoogleGenerativeAI(
        model=CHAT_MODEL, temperature=0.4 if mode == "analyze" else 0.2
    )
    response = (prompt | llm).invoke(
        {"context": context, "question": question, "history": history}
    )
    content = response.content
    if isinstance(content, list):  # newer Gemini returns a list of content blocks
        content = "".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in content
        )
    return content, docs