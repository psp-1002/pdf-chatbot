import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agent import run_agent
from github_utils import upload_to_github
from graph_build import build_graph, save_uploads
from graph_store import KnowledgeGraph

load_dotenv()
st.set_page_config(page_title="Chat with your PDFs (Knowledge Graph)", page_icon="🕸️", layout="wide")
st.title("🕸️ Chat with your PDFs: knowledge graph + agent")

if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY is missing. Add it to your .env file and restart.")
    st.stop()

# ---------- session state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "kg" not in st.session_state:
    st.session_state.kg = KnowledgeGraph.load()  # reuse the last graph if one was saved


DEMO_QUESTION = ("Is ICD-10 code K35.80 justified for this admission? Show every supporting and contradicting piece of "
                 "evidence, identify the most appropriate ICD-10 code if K35.80 is incorrect, explain why alternative codes "
                 "were rejected, and verify whether the insurance reimbursement requirements are satisfied.")


def fmt_args(args):
    return ", ".join("%s=%r" % (k, v) for k, v in args.items())


def show_sources(items, expanded=True):
    if not items:
        return
    with st.expander("Sources", expanded=expanded):
        for it in items:
            st.markdown("**%s**" % it["title"])
            if it.get("img"):
                st.image(it["img"], caption="Highlighted passage", width="stretch")
            else:
                st.caption(it["text"])


def show_trace(trace):
    if not trace:
        return
    with st.expander("Agent steps (%d tool calls)" % len(trace), expanded=False):
        for s in trace:
            st.markdown("**Step %d: `%s`** %s" % (s["step"], s["tool"], fmt_args(s["args"])))
            st.code(s["result"], language=None)


# ---------- sidebar: upload + build ----------
with st.sidebar:
    st.header("1. Upload PDFs")
    files = st.file_uploader("Drop one or more PDFs", type="pdf", accept_multiple_files=True)
    max_pages = st.number_input("Max pages per PDF (0 = all)", min_value=0, value=30, step=10)
    st.caption("About 7,000 characters of text = 1 model call while building the graph.")

    mode_label = st.radio("Answer mode", ["Strict (only from documents)", "Analyze (documents + general knowledge)"])
    mode = "analyze" if mode_label.startswith("Analyze") else "strict"
    max_steps = st.slider("Max agent steps", 3, 14, 10)
    verify = st.checkbox("Double-check answers against the evidence", value=True,
                         help="One or two extra model calls per question. Checks the answer against the evidence and, for audit-style questions, adds any missing required section.")
    domain_label = st.selectbox("Document type", ["General", "Clinical records and coding"],
                                help="Clinical mode tells the extractor about reports, ICD codes, and policies.")
    domain = "clinical" if domain_label.startswith("Clinical") else "general"

    token = os.getenv("GITHUB_TOKEN")
    repo = os.getenv("GITHUB_REPO")
    branch = os.getenv("GITHUB_BRANCH", "main")
    gh_ready = bool(token and repo)
    to_github = st.checkbox("Also save PDFs to GitHub", value=False, disabled=not gh_ready,
                            help=None if gh_ready else "Set GITHUB_TOKEN and GITHUB_REPO in .env to enable.")

    if st.button("Build knowledge graph", type="primary", disabled=not files):
        with st.spinner("Reading PDFs (scanned files are OCR'd first, which can be slow)..."):
            try:
                paths = save_uploads(files)
            except Exception as e:
                st.error("Could not save the files: %s" % e)
                st.stop()
        bar = st.progress(0.0, text="Starting...")
        last = [0.0]

        def prog(frac, msg):
            if frac is not None:
                last[0] = frac
            bar.progress(last[0], text=msg)

        try:
            kg, stats = build_graph(paths, max_pages=max_pages or None, progress=prog, domain=domain)
        except RuntimeError as e:          # for example OCR tool missing
            bar.empty()
            st.error(str(e))
            st.stop()
        except Exception as e:
            bar.empty()
            st.error("Building the graph failed: %s" % e)
            st.stop()
        bar.empty()

        if kg.stats()["facts"] == 0:
            st.error("No facts were extracted. The PDFs may have no readable text, or the model returned nothing.")
        else:
            st.session_state.kg = kg
            st.session_state.messages = []
            s = kg.stats()
            st.success("Graph built: %d entities, %d facts from %d PDF(s). %d model calls (%d cached)."
                       % (s["entities"], s["facts"], s["sources"], stats["calls"], stats["cache_hits"]))
            if stats["rejected"] or stats["repaired"]:
                st.info("Fact check on extraction: %d fact(s) corrected from the page text, %d dropped because the page did not support them."
                        % (stats["repaired"], stats["rejected"]))
            if stats["failed_windows"]:
                st.warning("%d section(s) returned unreadable output and were skipped." % stats["failed_windows"])
            if to_github:
                for f in files:
                    try:
                        link = upload_to_github(Path(f.name).name, f.getvalue(), token, repo, branch)
                        st.markdown("✅ [%s](%s)" % (f.name, link))
                    except Exception as e:
                        st.warning("GitHub upload failed for %s: %s" % (f.name, e))

    if st.button("Ask the ICD-10 demo question"):
        st.session_state.pending = DEMO_QUESTION

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- main area ----------
kg = st.session_state.kg
if kg is None:
    st.info("👈 Upload PDFs and click **Build knowledge graph** to start chatting.")
    st.stop()

s = kg.stats()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Entities", s["entities"])
c2.metric("Facts", s["facts"])
c3.metric("Documents", s["sources"])
c4.metric("Pages", s["pages"])

with st.expander("Explore the knowledge graph", expanded=False):
    n_nodes = st.slider("Entities to draw", 10, 80, 30)
    st.graphviz_chart(kg.to_dot(n_nodes), width="stretch")
    st.caption("Relation types in the graph")
    st.dataframe(kg.relation_counts(), width="stretch", hide_index=True)

# ---------- chat ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        show_sources(m.get("sources"), expanded=False)
        show_trace(m.get("trace"))

if q := (st.chat_input("Ask a question about your documents") or st.session_state.pop("pending", None)):
    st.chat_message("user").write(q)
    history = "\n".join("%s: %s" % (m["role"], m["content"]) for m in st.session_state.messages[-6:])

    with st.chat_message("assistant"):
        status = st.status("Agent is working...", expanded=True)
        try:
            result = run_agent(
                q, kg, history, mode=mode, max_steps=max_steps, verify=verify,
                on_step=lambda st_: status.write("**Step %d** `%s` %s" % (st_["step"], st_["tool"], fmt_args(st_["args"]))),
            )
        except Exception as e:
            status.update(label="The agent failed", state="error")
            st.error("Something went wrong: %s" % e)
            st.stop()
        status.update(label="Finished after %d tool call(s)" % len(result["trace"]), state="complete", expanded=False)
        st.write(result["answer"])
        if result.get("revised"):
            st.caption("The fact check corrected this answer. See the last step in Agent steps.")
        show_sources(result["sources"])
        show_trace(result["trace"])

    st.session_state.messages += [
        {"role": "user", "content": q},
        {"role": "assistant", "content": result["answer"], "sources": result["sources"], "trace": result["trace"]},
    ]
