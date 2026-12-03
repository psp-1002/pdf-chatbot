"""Agent that answers questions by calling knowledge-graph tools in a plan -> act -> observe loop."""
import re
from collections import defaultdict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from llm_utils import get_llm, text_of, with_retry

SYSTEM = """You are a research agent. You answer questions about the user's documents using a knowledge graph
that was built from them. You work in steps: decide what to look up, call a tool, read the result, and repeat
until you have enough evidence. Then write the final answer.

Tools:
- search_entities(query): find the exact entity names in the graph. Usually your first step.
- get_facts(entity, relation): facts about one entity (both directions). Optional relation filter.
- find_path(entity_a, entity_b): how two entities are connected. Use it for multi-step questions.
- graph_overview(): main entities, topic clusters, relation types. Use it for broad or "whole collection" questions.
- search_text(keywords): keyword search over the page text. Use it when the graph has no answer.
- get_passage(source, page): read a whole page, for exact values or wording.
- get_document_facts(source): every fact from one document. With no argument it lists all documents.
- compare_evidence(topic): all facts that mention a topic, grouped by document. Use it to check where
  documents agree or conflict.
- get_rules_and_requirements(): every rule, requirement, and definition in the documents, with the source quote.

Rules:
- Facts about the documents must come ONLY from tool results. Never invent them.
- Cite each fact as [S1 p.12] using the source ids that appear in tool results.
- If you cannot find something, say exactly what is missing.
- Keep the final answer clear and short.

For verification, audit, or "is X justified" questions, work through these steps:
1. Call get_document_facts() to see the documents, then read the facts of every relevant document.
2. Call get_rules_and_requirements() to get every rule, requirement, and option definition. Copy definitions and rules
   word for word from the quoted source text. Never paraphrase them from memory.
3. For every rule, take its trigger words (for example a complication it mentions) and call compare_evidence on them.
   Also compare how each document describes the main subject itself (for example the diagnosis).
4. If the question names something that is not in the documents (for example a code the user proposes), treat it as the
   claim to be tested.
5. Write the answer with exactly these headings, in this order:
   Supporting evidence
   Contradicting or missing evidence
   Rules applied: quote every rule and say for each whether it applies and why.
   Agreement across documents: for each key topic say which documents agree. Label every difference as a contradiction
   (sources really disagree) or a discrepancy (different wording or level of detail, no real disagreement) and say why.
   Conclusion: finish with one line "Best answer: <one choice>". Commit to the single best-supported choice. Do not write
   "X or Y", "if applicable", or "such as". If the evidence is thin, still commit, then add one sentence on what would change it.
   Alternatives considered and why rejected: for each option quote its definition, then give the reason from that
   definition and the documents.
   Requirements checklist: each requirement with a status (met, not met, at risk) and its evidence. For a consistency
   requirement, compare both the proposed value and your recommended value with what the documents say.
6. Cite every item. A fact with no source must not be in the answer.

Sources:
{legend}

{mode_text}"""

STRICT = "Do not use outside knowledge. If the documents do not contain the answer, say so."
ANALYZE = ("After the document-based answer you MAY add a section titled \"General knowledge (not from your documents)\" "
           "to explain or interpret. Never state a definite diagnosis and never suggest medicines or doses. "
           "For medical documents, compare values with reference ranges printed in the document, flag high or low values, "
           "and end with: \"This is educational information, not a diagnosis. Please consult a doctor.\"")


def make_tools(kg, evidence):
    def note(rows):
        for _, _, _, evs in rows:
            for e in evs:
                evidence[(e["sid"], e["page"])].append(e.get("quote", ""))

    @tool
    def search_entities(query: str) -> str:
        """Find entities in the knowledge graph whose name matches the query. Returns exact names."""
        hits = kg.search_entities(query)
        if not hits:
            return "No entity matches '%s'. Try other words, search_text, or graph_overview." % query
        return "\n".join("%d. %s (%s), %d facts" % (i, kg.label(n), kg.g.nodes[n]["type"], kg.g.degree(n))
                         for i, (_, n) in enumerate(hits, 1))

    @tool
    def get_facts(entity: str, relation: str = "") -> str:
        """List facts about an entity (incoming and outgoing). Optionally filter by relation, for example 'uses'."""
        n = kg.resolve(entity)
        if n is None:
            close = ", ".join(kg.label(x) for _, x in kg.search_entities(entity, 4)) or "none"
            return "No entity named '%s'. Closest names: %s." % (entity, close)
        rows = kg.facts_for(n, relation)
        if not rows:
            return "%s has no facts%s." % (kg.label(n), " with relation '%s'" % relation if relation else "")
        note(rows[:30])
        more = "\n(%d more facts not shown)" % (len(rows) - 30) if len(rows) > 30 else ""
        return "Facts about %s:\n%s%s" % (kg.label(n), "\n".join("- " + kg.fmt_fact(r, True) for r in rows[:30]), more)

    @tool
    def find_path(entity_a: str, entity_b: str) -> str:
        """Find the shortest chain of facts connecting two entities."""
        a, b = kg.resolve(entity_a), kg.resolve(entity_b)
        if a is None or b is None:
            return "Could not find: %s." % ", ".join(x for x, y in ((entity_a, a), (entity_b, b)) if y is None)
        rows = kg.path_facts(a, b)
        if rows is None:
            return "No connection between %s and %s within 6 hops." % (kg.label(a), kg.label(b))
        note(rows)
        return "Path with %d hop(s):\n%s" % (len(rows), "\n".join("- " + kg.fmt_fact(r, True) for r in rows))

    @tool
    def graph_overview() -> str:
        """Summarise the whole graph: size, main entities, topic clusters, and relation types."""
        o = kg.overview()
        s = o["stats"]
        lines = ["Graph: %d entities, %d facts, %d sources, %d pages." % (s["entities"], s["facts"], s["sources"], s["pages"]),
                 "Main entities: " + ", ".join(kg.label(n) for n in o["top"])]
        for i, c in enumerate(o["communities"], 1):
            lines.append("Cluster %d: %s" % (i, ", ".join(kg.label(n) for n in c)))
        lines.append("Common relations: " + ", ".join("%s (%d)" % (r["relation"], r["count"]) for r in o["relations"]))
        return "\n".join(lines)

    @tool
    def search_text(keywords: str) -> str:
        """Keyword search over the page text of all documents. Use when the graph lacks the answer."""
        hits = kg.search_text(keywords)
        if not hits:
            return "No page contains those words."
        for _, sid, page, _ in hits:
            evidence[(sid, page)].append("")
        return "\n".join("[%s p.%d] ...%s..." % (sid, page, snip) for _, sid, page, snip in hits)

    @tool
    def get_passage(source: str, page: int) -> str:
        """Read the full text of one page. source is a source id such as S1."""
        sid = kg.source_by_ref(source)
        if sid is None:
            return "Unknown source '%s'. Known: %s." % (source, ", ".join(kg.sources))
        text = kg.get_page(sid, page)
        if not text:
            return "No text stored for %s page %s." % (sid, page)
        evidence[(sid, int(page))].append("")
        return "[%s p.%s]\n%s" % (sid, page, text[:3500])

    @tool
    def get_document_facts(source: str = "") -> str:
        """List every fact from one document (source id like S2 or part of its name). With no source, list all documents."""
        if not source.strip():
            return "Documents:\n" + "\n".join("%s = %s (%d pages, %d facts)" % r for r in kg.doc_summary())
        sid = kg.source_by_ref(source)
        if sid is None:
            return "Unknown source '%s'. Known: %s." % (source, ", ".join("%s=%s" % (k, v["name"]) for k, v in kg.sources.items()))
        rows = kg.facts_from_source(sid)
        if not rows:
            return "No facts were extracted from %s." % kg.sources[sid]["name"]
        note(rows[:60])
        more = "\n(%d more facts not shown)" % (len(rows) - 60) if len(rows) > 60 else ""
        return "Facts from %s (%s):\n%s%s" % (sid, kg.sources[sid]["name"], "\n".join("- " + kg.fmt_fact(r, True) for r in rows[:60]), more)

    @tool
    def compare_evidence(topic: str) -> str:
        """Find all facts that mention a topic (for example 'perforation'), grouped by document, with supporting quotes."""
        grouped = kg.search_facts(topic)
        if not grouped:
            return "No facts mention '%s'. Try search_text for the raw page text." % topic
        lines = []
        for sid, rows in grouped.items():
            lines.append("%s (%s):" % (sid, kg.sources[sid]["name"]))
            note(rows[:12])
            for r in rows[:12]:
                q = next((e["quote"] for e in r[3] if e["sid"] == sid and e["quote"]), "")
                lines.append("- %s%s" % (kg.fmt_fact(r), ' | quote: "%s"' % q[:120] if q else ""))
        return "\n".join(lines)

    @tool
    def get_rules_and_requirements() -> str:
        """List every rule, requirement, and definition found in the documents, with the source quote."""
        rows = kg.rules_and_requirements()
        if not rows:
            return "No rules, requirements, or definitions were extracted. Use search_text to look for them."
        note(rows[:60])
        more = "\n(%d more not shown)" % (len(rows) - 60) if len(rows) > 60 else ""
        return "Rules, requirements and definitions:\n%s%s" % ("\n".join("- " + kg.fmt_fact(r, True) for r in rows[:60]), more)

    return [search_entities, get_facts, find_path, graph_overview, search_text, get_passage,
            get_document_facts, compare_evidence, get_rules_and_requirements]


def build_sources(answer, evidence, kg, question, max_items=3):
    """Turn the citations in the answer into highlighted page images (falls back to plain text)."""
    from highlight import pick_sentences, render_highlight

    cited, seen = [], set()
    for sid, page in re.findall(r"(S\d+)\s*,?\s*p\.?\s*(\d+)", answer):
        if sid in kg.sources and (sid, int(page)) not in seen:
            seen.add((sid, int(page)))
            cited.append((sid, int(page)))
    items = []
    for sid, page in cited[:max_items]:
        quotes = [q for q in dict.fromkeys(evidence.get((sid, page), [])) if q]
        text = kg.get_page(sid, page)
        snippets = quotes or pick_sentences(text, question, answer)
        img = None
        if snippets:
            try:
                img = render_highlight(kg.sources[sid]["pdf_path"], page - 1, snippets)
            except Exception:
                img = None
        items.append({"title": "%s: %s - page %d" % (sid, kg.sources[sid]["name"], page), "img": img,
                      "text": " ... ".join(snippets) if snippets else text[:300]})
    return items


AUDIT_CHECK = """This is an audit-style question, so also check completeness and add anything missing from the evidence:
- The answer has these headings in order: Supporting evidence, Contradicting or missing evidence, Rules applied,
  Agreement across documents, Conclusion, Alternatives considered and why rejected, Requirements checklist.
- Rules applied: EVERY rule and requirement in the evidence is quoted, with whether it applies and why.
- Agreement across documents: it says which documents agree on each key topic, and labels each difference as a
  contradiction (sources really disagree) or a discrepancy (different wording or detail only).
- Conclusion ends with one line "Best answer: <one choice>" with no hedging such as "X or Y" or "if applicable".
- Each rejected option is rejected for a reason taken from its own definition and from the documents.
- Each requirement has a status (met, not met, at risk) with evidence.
- No statement relies on outside knowledge or has no source."""

AUDIT_WORDS = ("justif", "verify", "audit", "contradict", "supporting", "requirement", "complian", "eligible", "validate")
REQUIRED_SECTIONS = ["supporting evidence", "contradicting or missing evidence", "rules applied", "agreement across documents",
                     "conclusion", "alternatives considered", "requirements checklist"]


def is_audit_question(q):
    q = q.lower()
    return sum(w in q for w in AUDIT_WORDS) >= 2


def audit_gaps(answer):
    """Required parts of an audit answer that are missing (empty list when complete)."""
    low = answer.lower()
    gaps = [s for s in REQUIRED_SECTIONS if s not in low]
    m = re.search(r"best answer:\s*(.+)", answer, re.I)
    if not m:
        gaps.append("a final line 'Best answer: <one choice>'")
    elif re.search(r"\bor\b|if applicable|such as", m.group(1), re.I):
        gaps.append("a single committed 'Best answer' (no 'or', 'if applicable', or 'such as')")
    return gaps


VERIFY = """You are a careful fact checker and editor. Below are a question, a draft answer, and the evidence the answer was built from.
Check every claim in the draft against the evidence. Pay special attention to code definitions, numbers, names,
which source says what, and the citation ids.
Fix anything that is wrong, unsupported, or misread. Do not add facts that are not in the evidence.
Keep the citation style such as [S1 p.1].
{completeness}
If the draft is already correct and complete, return it unchanged. Return ONLY the final answer text.

QUESTION:
{question}

EVIDENCE (tool results):
{evidence}

DRAFT ANSWER:
{answer}"""


def verify_answer(llm, question, answer, raw_results, audit=False):
    """One extra model call that checks the draft against the tool results (and completes audit answers)."""
    evidence = "\n\n".join(raw_results)[:16000]
    prompt = VERIFY.format(completeness=AUDIT_CHECK if audit else "", question=question, evidence=evidence, answer=answer)
    fixed = text_of(with_retry(lambda: llm.invoke(prompt))).strip()
    if len(fixed) < 0.4 * len(answer):      # guard against an empty or truncated reply
        return answer
    return fixed


REPAIR = """The draft answer below is missing required parts: {gaps}.
Rewrite the full answer so that it contains them, using ONLY the evidence below. Keep correct content and citations
such as [S1 p.1]. Do not invent facts. The answer must use these headings in order: Supporting evidence,
Contradicting or missing evidence, Rules applied, Agreement across documents, Conclusion (ending with one line
"Best answer: <one choice>"), Alternatives considered and why rejected, Requirements checklist.
Return ONLY the final answer text.

QUESTION:
{question}

EVIDENCE (tool results):
{evidence}

DRAFT ANSWER:
{answer}"""


def repair_gaps(llm, question, answer, raw_results, gaps):
    evidence = "\n\n".join(raw_results)[:16000]
    prompt = REPAIR.format(gaps="; ".join(gaps), question=question, evidence=evidence, answer=answer)
    fixed = text_of(with_retry(lambda: llm.invoke(prompt))).strip()
    return answer if len(fixed) < 0.4 * len(answer) else fixed


def run_agent(question, kg, history="", mode="strict", max_steps=8, llm=None, on_step=None, verify=False):
    llm = llm or get_llm(0.2)
    evidence = defaultdict(list)
    tools = make_tools(kg, evidence)
    by_name = {t.name: t for t in tools}
    llm_t = llm.bind_tools(tools)
    legend = "\n".join("%s = %s" % (sid, s["name"]) for sid, s in kg.sources.items())
    messages = [
        SystemMessage(content=SYSTEM.format(legend=legend, mode_text=ANALYZE if mode == "analyze" else STRICT)),
        HumanMessage(content=("Chat history:\n%s\n\n" % history if history else "") + "Question: " + question),
    ]
    trace, answer, raw_results = [], None, []
    for _ in range(max_steps):
        ai = with_retry(lambda: llm_t.invoke(messages))
        messages.append(ai)
        calls = getattr(ai, "tool_calls", None) or []
        if not calls:
            answer = text_of(ai)
            break
        for tc in calls:
            name, args = tc["name"], tc.get("args") or {}
            try:
                result = str(by_name[name].invoke(args)) if name in by_name else "Unknown tool '%s'." % name
            except Exception as e:
                result = "Tool error: %s" % e
            step = {"step": len(trace) + 1, "tool": name, "args": args, "result": result[:1500]}
            trace.append(step)
            raw_results.append("[%s %s]\n%s" % (name, args, str(result)[:4000]))
            if on_step:
                on_step(step)
            messages.append(ToolMessage(content=result, tool_call_id=tc.get("id") or str(len(trace)), name=name))
    if not (answer or "").strip():
        messages.append(HumanMessage(content="Stop using tools. Write the final answer now using only the evidence "
                                             "gathered so far, with citations, and say what is missing."))
        answer = text_of(with_retry(lambda: llm.invoke(messages)))
    revised = False
    if verify and raw_results:
        audit = is_audit_question(question)
        checked = verify_answer(llm, question, answer, raw_results, audit=audit)
        revised = checked.strip() != answer.strip()
        trace.append({"step": len(trace) + 1, "tool": "verify_answer", "args": {},
                      "result": "The answer was corrected or completed after checking it against the evidence." if revised
                                else "Every claim matched the evidence. No changes."})
        answer = checked
        gaps = audit_gaps(answer) if audit else []
        if gaps:
            repaired = repair_gaps(llm, question, answer, raw_results, gaps)
            trace.append({"step": len(trace) + 1, "tool": "complete_answer", "args": {},
                          "result": "Missing parts were added: " + "; ".join(gaps)})
            revised = revised or repaired.strip() != answer.strip()
            answer = repaired
    return {"answer": answer, "trace": trace, "revised": revised,
            "sources": build_sources(answer, evidence, kg, question)}
