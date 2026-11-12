import os
from pathlib import Path
from highlight import pick_sentences, render_highlight
import streamlit as st
from dotenv import load_dotenv

from github_utils import upload_to_github
from rag import build_vectorstore, load_and_split, load_vectorstore, save_uploads, answer

load_dotenv()
st.set_page_config(page_title="Chat with your PDFs", page_icon="📚", layout="wide")
st.title("📚 Chat with your PDFs")

if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY is missing. Add it to your .env file and restart.")
    st.stop()

# ---------- session state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vs" not in st.session_state:
    st.session_state.vs = load_vectorstore()  # reuse a previous index if one exists

# ---------- sidebar: upload + process ----------
with st.sidebar:
    st.header("1. Upload PDFs")
    files = st.file_uploader("Drop one or more PDFs", type="pdf", accept_multiple_files=True)
    max_pages = st.number_input("Max pages per PDF (0 = all)", min_value=0, value=30, step=10)

    token = os.getenv("GITHUB_TOKEN")
    repo = os.getenv("GITHUB_REPO")
    branch = os.getenv("GITHUB_BRANCH", "main")
    gh_ready = bool(token and repo)
    to_github = st.checkbox(
        "Also save PDFs to GitHub",
        value=False,
        disabled=not gh_ready,
        help=None if gh_ready else "Set GITHUB_TOKEN and GITHUB_REPO in .env to enable.",
    )

    if st.button("Process documents", type="primary", disabled=not files):
        chunks = []
        with st.spinner("Reading PDFs (scanned files are OCR'd first, which can be slow)..."):
            paths = save_uploads(files)
            try:
                chunks = load_and_split(paths, max_pages=max_pages or None)
            except RuntimeError as e:
                st.error(str(e))
                st.stop()

        if not chunks:
            st.error("No text found, even after OCR.")
        else:
            st.info(f"{len(chunks)} chunks to embed (about {-(-len(chunks) // 90)} min on the free tier).")
            bar = st.progress(0.0, text="Embedding chunks...")
            st.session_state.vs = build_vectorstore(chunks, progress=bar.progress)
            bar.empty()
            st.session_state.messages = []
            st.success(f"Indexed {len(files)} PDF(s) into {len(chunks)} chunks.")

            if to_github:
                for f in files:
                    try:
                        link = upload_to_github(Path(f.name).name, f.getvalue(), token, repo, branch)
                        st.markdown(f"✅ [{f.name}]({link})")
                    except Exception as e:
                        st.warning(f"GitHub upload failed for {f.name}: {e}")

    if Path("data").exists():
        indexed = sorted(p.name for p in Path("data").glob("*.pdf"))
        if indexed:
            st.divider()
            st.caption("PDFs in local data/ folder:")
            for n in indexed:
                st.write(f"• {n}")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- chat ----------
if st.session_state.vs is None:
    st.info("👈 Upload PDFs and click **Process documents** to start chatting.")
    st.stop()


def build_sources(docs, question, reply, max_items=3):
    items, seen = [], set()
    for d in docs:
        src = d.metadata.get("source")
        page_no = d.metadata.get("page", 0)
        if (src, page_no) in seen:
            continue
        seen.add((src, page_no))
        snippets = pick_sentences(d.page_content, question, reply)
        pdf_path = d.metadata.get("pdf_path") or str(Path("data") / str(src))
        img = None
        if snippets:
            try:
                img = render_highlight(pdf_path, page_no, snippets)
            except Exception:
                img = None
        text = " ... ".join(snippets) if snippets else d.page_content[:300]
        items.append({"title": f"{src} - page {page_no + 1}", "img": img, "text": text})
        if len(items) >= max_items:
            break
    return items


def show_sources(items, expanded=True):
    with st.expander("Sources", expanded=expanded):
        for it in items:
            st.markdown(f"**{it['title']}**")
            if it["img"]:
                st.image(it["img"], caption="Highlighted passage", use_container_width=True)
            else:
                st.caption(it["text"])


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("sources"):
            show_sources(m["sources"], expanded=False)

if q := st.chat_input("Ask a question about your documents"):
    st.chat_message("user").write(q)
    history = "\n".join(f"{m['role']}: {m['content']}" for m in st.session_state.messages[-6:])

    with st.spinner("Thinking..."):
        reply, docs = answer(st.session_state.vs, q, history)
        sources = build_sources(docs, q, reply)

    with st.chat_message("assistant"):
        st.write(reply)
        show_sources(sources)

    st.session_state.messages += [
        {"role": "user", "content": q},
        {"role": "assistant", "content": reply, "sources": sources},
    ]