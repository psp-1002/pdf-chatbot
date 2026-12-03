"""router.py - adaptive RAG: send each question to the CHEAPEST system that can answer it.

    simple question            -> classic RAG (1 LLM call, few tokens)
    relational / multi-doc     -> knowledge-graph agent (many LLM calls, many tokens)

Decision ladder (cheapest first):
    1. Rules           -> 0 tokens. Keywords + question shape.
    2. LLM classifier  -> ~100 tokens. Only when the rules are unsure.
    3. Escalation      -> if classic says "I couldn't find that", retry with the graph agent.
Every LLM call is measured with LangChain's usage callback, so savings are real numbers.
"""
import re

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_google_genai import ChatGoogleGenerativeAI

from rag import answer as classic_answer, load_vectorstore

ROUTER_MODEL = "gemini-3.5-flash-lite"  # smallest/cheapest model is enough for a 1-word label
NOT_FOUND = "couldn't find"             # phrase classic RAG uses when context is missing

# Words that signal the question needs relationships between facts / documents
COMPLEX_HINTS = [
    "justify", "justified", "contradict", "contradicting", "supporting", "evidence",
    "compare", "comparison", "consistent", "inconsistent", "verify", "requirement",
    "requirements", "relationship", "relate", "across", "between", "all documents",
    "every", "which documents", "why", "explain why", "reject", "alternative",
    "satisfied", "conflict", "agree",
]
# Words that on their own mean "link facts across documents"
STRONG_HINTS = ["contradict", "contradicting", "conflict", "compare", "consistent",
                "inconsistent", "agree", "justify", "justified", "verify"]
# Openers of short factual lookups
SIMPLE_OPENERS = ("what is", "what was", "who", "when", "where", "how many", "how much",
                  "which date", "list the", "name the", "what are the")


# ---------- step 1: free rule-based routing ----------
def rule_route(question):
    """Return ('classic' | 'graph' | None, reason). None = rules are unsure."""
    q = question.lower().strip()
    words = len(q.split())
    hits = [h for h in COMPLEX_HINTS if re.search(rf"\b{re.escape(h)}\b", q)]
    parts = q.count("?") + q.count(" and ") + q.count(",")

    strong = [h for h in STRONG_HINTS if re.search(rf"\b{re.escape(h)}\b", q)]
    if strong or len(hits) >= 2 or (hits and words > 25) or parts >= 4:
        return "graph", f"complex signals: {hits[:4]}, {words} words"
    if not hits and words <= 15 and q.startswith(SIMPLE_OPENERS):
        return "classic", "short factual lookup"
    return None, f"unsure ({hits or 'no hints'}, {words} words)"


# ---------- step 2: tiny LLM classifier (only when unsure) ----------
CLASSIFY_PROMPT = """Classify the question for a document Q&A system.
SIMPLE = one fact, answerable from a single passage.
COMPLEX = needs linking facts across several documents, rules, contradictions or justification.
Reply with exactly one word: SIMPLE or COMPLEX.

Question: {q}"""


def llm_route(question):
    llm = ChatGoogleGenerativeAI(model=ROUTER_MODEL, max_output_tokens=5)
    out = llm.invoke(CLASSIFY_PROMPT.format(q=question)).content
    if isinstance(out, list):
        out = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in out)
    return ("graph" if "COMPLEX" in out.upper() else "classic"), f"LLM said {out.strip()}"


# ---------- the graph system ----------
def run_graph(question, max_steps=10, verify=True):
    """Run the knowledge-graph agent exactly the way evaluate.py does."""
    from types import SimpleNamespace
    import evaluate
    args = SimpleNamespace(steps=max_steps, verify=verify)
    text, _steps = evaluate.run_graph(question, args)
    return text


# ---------- main entry point ----------
def _tokens(cb):
    """Sum input+output tokens over every model the callback saw."""
    return sum(u.get("total_tokens", 0) for u in cb.usage_metadata.values())


def route_and_answer(question, vs=None, history="", use_llm_router=True):
    """Answer with the cheapest adequate system.

    Returns dict: answer, system ('classic' | 'graph' | 'classic->graph'), reason, tokens, sources.
    """
    vs = vs or load_vectorstore()
    trace = {"router_tokens": 0, "classic_tokens": 0, "graph_tokens": 0}

    route, reason = rule_route(question)
    if route is None and use_llm_router:
        try:
            with get_usage_metadata_callback() as cb:
                route, reason = llm_route(question)
            trace["router_tokens"] = _tokens(cb)
        except Exception as e:  # classifier down -> try cheap classic, escalation still protects us
            route, reason = None, f"LLM router failed ({type(e).__name__}), defaulting to classic"
    route = route or "classic"  # no LLM router -> try cheap first, escalation is the safety net

    sources = []
    if route == "classic":
        with get_usage_metadata_callback() as cb:
            text, docs = classic_answer(vs, question, history)
        trace["classic_tokens"] = _tokens(cb)
        sources = docs
        if NOT_FOUND in text.lower():  # step 3: escalate only when classic failed
            route, reason = "classic->graph", reason + " | classic found nothing, escalated"
            with get_usage_metadata_callback() as cb:
                text = run_graph(question)
            trace["graph_tokens"] = _tokens(cb)
    else:
        with get_usage_metadata_callback() as cb:
            text = run_graph(question)
        trace["graph_tokens"] = _tokens(cb)

    trace["total_tokens"] = sum(trace.values())
    return {"answer": text, "system": route, "reason": reason, "tokens": trace, "sources": sources}


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What was the final diagnosis?"
    r = route_and_answer(q)
    print(f"\nSYSTEM: {r['system']}   ({r['reason']})")
    print(f"TOKENS: {r['tokens']}\n")
    print(r["answer"])
