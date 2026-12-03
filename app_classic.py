"""app.py - the Streamlit UI. Run with:  streamlit run app.py"""
import os

import streamlit as st
from dotenv import load_dotenv

from rag import save_uploads, load_and_split, build_vectorstore, load_vectorstore, answer
from github_utils import upload_to_github

load_dotenv()
st.set_page_config(page_title="Chat with your PDFs", page_icon="📚")
st.title("📚 Chat with your PDFs")

# ---------- API key check ----------
if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY is missing. Add it to your .env file and restart the app.")
    st.stop()

GH_TOKEN = os.getenv("GITHUB_TOKEN")
GH_REPO = os.getenv("GITHUB_REPO")
GH_BRANCH = os.getenv("GITHUB_BRANCH") or "main"
github_ready = bool(GH_TOKEN and GH_REPO)

# ---------- session state (survives Streamlit reruns) ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vs" not in st.session_state:
    st.session_state.vs = load_vectorstore()

# ---------- sidebar: upload + process ----------
with st.sidebar:
    st.header("Your documents")
    files = st.file_uploader("Drop one or more PDFs", type="pdf", accept_multiple_files=True)
    max_pages = st.number_input("Max pages per PDF (0 = all)", min_value=0, value=30, step=10)
    push = st.checkbox(
        "Also save PDFs to GitHub",
        disabled=not github_ready,
        help="Set GITHUB_TOKEN and GITHUB_REPO in .env to enable this.",
    )

    if st.button("Process documents", type="primary", disabled=not files):
        with st.spinner("Reading PDFs (scanned files are OCR'd first, which can be slow)..."):
            paths = save_uploads(files)
            try:
                chunks = load_and_split(paths, max_pages=max_pages or None)
            except RuntimeError as e:
                st.error(str(e))
                st.stop()

        if not chunks:
            st.error("No text found, even after OCR.")
            st.stop()

        st.info(f"{len(chunks)} chunks to embed (about {-(-len(chunks) // 90)} min on the free tier).")
        bar = st.progress(0.0, text="Embedding chunks...")
        try:
            vs = build_vectorstore(
                chunks, progress=lambda f: bar.progress(f, text=f"Embedding... {int(f * 100)}%")
            )
        except Exception as e:
            st.error(f"Indexing failed: {e}")
            st.stop()

        st.session_state.vs = vs
        st.session_state.messages = []  # new documents -> fresh chat
        st.success(f"Indexed {len(chunks)} chunks from {len(paths)} file(s).")

        if push:
            for p in paths:
                try:  # one failure shouldn't stop the other uploads
                    url = upload_to_github(p, GH_REPO, GH_TOKEN, GH_BRANCH)
                    st.markdown(f"✅ Uploaded [{p.name}]({url})")
                except Exception as e:
                    st.warning(f"GitHub upload failed for {p.name}: {e}")

# ---------- guard ----------
if st.session_state.vs is None:
    st.info("Upload PDFs in the sidebar and click **Process documents** to start.")
    st.stop()

# ---------- chat history ----------
for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["content"])

# ---------- chat input ----------
if q := st.chat_input("Ask something about your documents"):
    st.chat_message("user").write(q)
    history = "\n".join(f"{m['role']}: {m['content']}" for m in st.session_state.messages[-6:])

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                reply, docs = answer(st.session_state.vs, q, history)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                st.stop()
        st.write(reply)
        sources = sorted({(str(d.metadata.get("source")), d.metadata.get("page", 0) + 1) for d in docs})
        with st.expander("Sources"):
            for src, page in sources:
                st.caption(f"{src} – page {page}")

    st.session_state.messages += [
        {"role": "user", "content": q},
        {"role": "assistant", "content": reply},
    ]
