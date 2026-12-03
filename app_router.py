"""app_router.py - chat UI for the adaptive router.  Run:  python -m streamlit run app_router.py

Every answer shows a badge: which system answered (classic / graph / escalated), why, and its tokens.
The sidebar keeps a running total and compares it with "always use the graph agent".

Upload PDFs in the sidebar: one button builds BOTH indexes from the same files -
chroma_db/ for classic RAG and kg_store/ for the knowledge-graph agent.
"""
import os

import streamlit as st
from dotenv import load_dotenv

from rag import build_vectorstore, load_and_split, load_vectorstore, save_uploads
from router import route_and_answer

load_dotenv()
st.set_page_config(page_title="Adaptive RAG router", page_icon="🧭")
st.title("🧭 Adaptive RAG router")
st.caption("Simple questions go to classic RAG, relational ones to the knowledge-graph agent.")

if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY is missing. Add it to your .env file and restart the app.")
    st.stop()

BADGE = {  # system -> (colour, label)
    "classic": ("green", "classic RAG"),
    "graph": ("violet", "knowledge graph"),
    "classic->graph": ("orange", "classic → escalated to graph"),
}

# ---------- session state ----------
if "vs" not in st.session_state:
    st.session_state.vs = load_vectorstore()
if "messages" not in st.session_state:
    st.session_state.messages = []  # {"role", "content", "meta"?}
if "stats" not in st.session_state:
    st.session_state.stats = {"questions": 0, "tokens": 0, "classic": 0, "graph": 0, "classic->graph": 0}


def badge_line(meta):
    colour, label = BADGE.get(meta["system"], ("gray", meta["system"]))
    t = meta["tokens"]
    parts = [f"router {t['router_tokens']:,}", f"classic {t['classic_tokens']:,}", f"graph {t['graph_tokens']:,}"]
    return (f":{colour}-background[**{label}**] &nbsp; **{t['total_tokens']:,} tokens** "
            f"({' · '.join(parts)})  \n:gray[why: {meta['reason']}]")


def make_progress(bar, label):
    """Progress callback that accepts (fraction), (done, total) or (fraction/done, ..., text)."""
    def prog(*args, **kwargs):
        nums = [a for a in args if isinstance(a, (int, float))]
        text = next((a for a in args if isinstance(a, str)), kwargs.get("text", ""))
        frac = nums[0] / nums[1] if len(nums) >= 2 and nums[1] else (nums[0] if nums else 0)
        bar.progress(min(max(float(frac), 0.0), 1.0), text=f"{label} {text}".strip())
    return prog


def process(files, max_pages, domain):
    """Save PDFs, then build the classic index and the knowledge graph from the SAME files."""
    from graph_build import build_graph

    with st.spinner("Reading PDFs..."):
        paths = save_uploads(files)
        try:
            chunks = load_and_split(paths, max_pages=max_pages)
        except RuntimeError as e:
            st.error(str(e))
            return
    if not chunks:
        st.error("No text found in these PDFs.")
        return

    bar1 = st.progress(0.0, text="1/2 Classic index...")
    try:
        st.session_state.vs = build_vectorstore(chunks, progress=make_progress(bar1, "1/2 Classic index"))
    except Exception as e:
        st.error(f"Classic indexing failed: {e}")
        return
    bar1.progress(1.0, text=f"1/2 Classic index: {len(chunks)} chunks")

    bar2 = st.progress(0.0, text="2/2 Knowledge graph...")
    try:
        _kg, stats = build_graph(paths, max_pages=max_pages,
                                 progress=make_progress(bar2, "2/2 Knowledge graph"), domain=domain)
    except Exception as e:
        st.error(f"Graph building failed: {e}. Classic RAG still works; graph questions will fail.")
        return
    bar2.progress(1.0, text="2/2 Knowledge graph: done")

    st.session_state.messages = []
    st.success(f"Ready: {len(paths)} PDF(s), {len(chunks)} chunks. Graph: {stats}")


# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    use_llm = st.toggle("Use LLM classifier when rules are unsure", value=True,
                        help="Off = unsure questions try classic first; escalation still applies.")
    assume_graph = st.number_input("Graph agent cost per question (tokens)", min_value=1000,
                                   value=28077, step=1000,
                                   help="Your measured K35.80 graph run. Used only for the savings estimate.")

    st.header("This session")
    s = st.session_state.stats
    if s["questions"]:
        always_graph = s["questions"] * assume_graph
        saved = 100 * (1 - s["tokens"] / always_graph)
        c1, c2 = st.columns(2)
        c1.metric("Questions", s["questions"])
        c2.metric("Tokens used", f"{s['tokens']:,}")
        st.metric("Saved vs always graph", f"{saved:.0f}%",
                  help=f"Always graph ≈ {always_graph:,} tokens (estimate)")
        st.caption(f"classic: {s['classic']} · graph: {s['graph']} · escalated: {s['classic->graph']}")
    else:
        st.caption("Ask a question to start counting.")


    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    max_pages = st.number_input("Max pages per PDF (0 = all)", min_value=0, value=0, step=10)
    domain = st.text_input("Graph domain", value="general",
                           help="Same value you would choose in app.py, e.g. general or medical.")
    if st.button("Process documents", type="primary", disabled=not files):
        process(files, max_pages or None, domain.strip() or "general")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.stats = {k: 0 for k in s}
        st.rerun()

# ---------- guard ----------
if st.session_state.vs is None:
    st.info("Upload PDFs in the sidebar and click **Process documents** to start.")
    st.stop()

# ---------- chat history ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("meta"):
            st.markdown(badge_line(m["meta"]))

# ---------- new question ----------
if q := st.chat_input("Ask about your documents"):
    st.chat_message("user").markdown(q)
    history = "\n".join(f"{m['role']}: {m['content']}" for m in st.session_state.messages[-6:])

    with st.chat_message("assistant"):
        with st.spinner("Routing and answering..."):
            try:
                r = route_and_answer(q, vs=st.session_state.vs, history=history, use_llm_router=use_llm)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                st.stop()
        meta = {"system": r["system"], "reason": r["reason"], "tokens": r["tokens"]}
        st.markdown(r["answer"])
        st.markdown(badge_line(meta))
        if r["sources"]:
            with st.expander("Sources"):
                for src, page in sorted({(str(d.metadata.get("source")), d.metadata.get("page", 0) + 1)
                                         for d in r["sources"]}):
                    st.caption(f"{src} – page {page}")

    st.session_state.messages += [
        {"role": "user", "content": q},
        {"role": "assistant", "content": r["answer"], "meta": meta},
    ]
    s = st.session_state.stats
    s["questions"] += 1
    s["tokens"] += r["tokens"]["total_tokens"]
    s[r["system"]] = s.get(r["system"], 0) + 1
    st.rerun()  # refresh the sidebar totals