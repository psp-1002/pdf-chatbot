"""Turn PDFs into a knowledge graph: read pages, ask the LLM for triples, merge them into the graph."""
import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

from graph_store import KnowledgeGraph, norm, norm_rel
from llm_utils import default_model, get_llm, parse_json, text_of, with_retry

DATA_DIR = Path("data")
STORE_DIR = "kg_store"
WINDOW_CHARS = 7000  # about one model call per this much text

EXTRACT_PROMPT = """You extract a knowledge graph from document text.
The text contains page markers like [[PAGE 12]].

Return ONLY JSON in exactly this shape:
{"triples": [{"subject": "", "subject_type": "", "relation": "", "object": "", "object_type": "", "page": 12, "quote": ""}]}

Rules:
- Use short canonical names (for example "RAG", not "the RAG approach"). Replace pronouns with the real name.
- relation: lowercase snake_case. Prefer: is_a, part_of, uses, causes, treats, reduces, increases, measures,
  has_value, has_reference_range, located_in, defined_as, compared_with, related_to.
- Types: Concept, Person, Organization, Tool, Test, Condition, Value, Place, Event, Other.
- For measurements or tables, write the number as its own triple, for example
  {"subject": "Hemoglobin", "relation": "has_value", "object": "15 g/dl", "object_type": "Value"}
  and add has_reference_range when a range is printed.
- page: the number from the closest [[PAGE n]] marker before the fact.
- quote: a short exact snippet (at most 25 words) copied from the text that supports the fact.
- Only facts stated in the text. No outside knowledge. Skip trivial or repeated facts. At most 40 triples.
"""

DOMAINS = {
    "general": "",
    "clinical": """
DOMAIN: clinical records, medical coding guidelines, and insurance policies.
- Create a node for the document itself (type Document), named from its title, for example "CT Scan Report" or
  "Insurance Policy". Link facts to it with relations such as has_symptom, has_finding, has_impression,
  has_final_diagnosis, has_procedure, has_value, has_rule, requires.
- Types: Patient, Document, Symptom, Finding, Diagnosis, Procedure, Test, Value, ICDCode, Rule, Requirement, Condition, Organization.
- Keep negations inside the object text: "No perforation", never just "Perforation".
- Keep qualifiers. "Acute uncomplicated appendicitis", "Acute suppurative appendicitis" and "Acute appendicitis"
  are different diagnoses. Do not shorten them.
- Lab results: (Test, has_value, "18.5 x10^9/L", Value). When a flag such as High or Low is printed, add (Test, has_flag, "High", Value).
- ICD codes: (K35.80, defined_as, "Unspecified acute appendicitis"). Copy the code and its description exactly as
  written on the SAME line. Never take a description from a neighbouring line or from a heading above the list.
- Rules and policies: (Coding Guidelines, has_rule, "<the rule as one full sentence>", Rule).
  Policy requirements: (Reimbursement Policy, requires, "CT confirmation", Requirement). Keep AND / OR wording in the object text.
- Patient facts: (Patient, has_history, "Type 2 Diabetes", Condition), insurance, dates.
""",
}



def save_uploads(files):
    """Save Streamlit UploadedFile objects to ./data and return their paths."""
    DATA_DIR.mkdir(exist_ok=True)
    paths = []
    for f in files:
        p = DATA_DIR / Path(f.name).name
        p.write_bytes(f.getvalue())
        paths.append(p)
    return paths


def read_pages(path, max_pages=None):
    """Return ([(page_number, text)], path_actually_read). Scanned PDFs are OCR'd first when possible."""
    read_path = path
    try:
        from rag import needs_ocr, ocr_pdf
        if needs_ocr(path):
            read_path = ocr_pdf(path, max_pages)
    except ImportError:
        pass
    reader = PdfReader(str(read_path))
    n = len(reader.pages)
    limit = min(n, max_pages) if max_pages else n
    pages = []
    for i in range(limit):
        text = (reader.pages[i].extract_text() or "").strip()
        if text:
            pages.append((i + 1, text))
    return pages, read_path


def make_windows(pages, max_chars=WINDOW_CHARS):
    """Group page text into windows of about max_chars, keeping [[PAGE n]] markers."""
    windows, cur, cur_len, cur_pages = [], [], 0, []

    def flush():
        nonlocal cur, cur_len, cur_pages
        if cur:
            windows.append({"pages": sorted(set(cur_pages)), "text": "\n".join(cur)})
        cur, cur_len, cur_pages = [], 0, []

    for no, text in pages:
        segs = [text[i: i + max_chars] for i in range(0, len(text), max_chars)] or [""]
        for seg in segs:
            piece = "[[PAGE %d]]\n%s\n" % (no, seg)
            if cur and cur_len + len(piece) > max_chars:
                flush()
            cur.append(piece)
            cur_len += len(piece)
            cur_pages.append(no)
    flush()
    return windows


def parse_triples(raw, default_page, valid_pages):
    data = parse_json(raw)
    items = data.get("triples") if isinstance(data, dict) else (data if isinstance(data, list) else None)
    out = []
    for t in items or []:
        if not isinstance(t, dict):
            continue
        s, r, o = (str(t.get(k) or "").strip() for k in ("subject", "relation", "object"))
        if not (s and r and o) or len(s) > 100 or len(o) > 200 or s.lower() == o.lower():
            continue
        try:
            page = int(t.get("page"))
        except (TypeError, ValueError):
            page = default_page
        if page not in valid_pages:
            page = default_page
        out.append({"subject": s, "subject_type": str(t.get("subject_type") or "Other"), "relation": r,
                    "object": o, "object_type": str(t.get("object_type") or "Other"),
                    "page": page, "quote": str(t.get("quote") or "")[:300]})
    return out


def _tokens(s):
    return set(norm(s).split())      # lower case, no leading article, plural endings removed


def _coverage(needle, hay_tokens):
    t = _tokens(needle)
    return len(t & hay_tokens) / len(t) if t else 1.0


def _code_like(s):
    s = str(s).strip()
    return bool(re.search(r"\d", s)) and len(s) <= 20


def verify_triple(t, page_text):
    """Check an extracted fact against the page it came from.
    Returns ("ok" | "repaired" | "rejected", triple). Codes get their description copied from the page line."""
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    if not lines:
        return "ok", t
    subj, obj, quote = t["subject"], t["object"], t["quote"].strip()

    if norm_rel(t["relation"]) == "defined_as" and _code_like(subj):
        for ln in lines:                                  # take the definition straight from the line with the code
            m = re.search(re.escape(subj), ln, re.I)
            if m:
                rest = ln[m.end():].strip(" -:\u2013\u2014\t")
                if rest:
                    same = _tokens(rest) == _tokens(obj)
                    return ("ok" if same else "repaired"), dict(t, object=rest[:200], quote=ln[:300])
        return "rejected", t

    def supports(line):
        lt = _tokens(line)
        if _coverage(obj, lt) < 0.6:
            return False
        return not _code_like(subj) or _coverage(subj, lt) >= 1.0

    page_norm = " ".join(re.findall(r"[a-z0-9]+", page_text.lower()))
    q_norm = " ".join(re.findall(r"[a-z0-9]+", quote.lower()))
    if quote and q_norm in page_norm and supports(quote):
        return "ok", t
    candidates = lines + [lines[i] + " " + lines[i + 1] for i in range(len(lines) - 1)]
    best = [c for c in candidates if supports(c)]
    if best:
        best.sort(key=lambda c: len(c))                    # the shortest supporting line is the tightest quote
        return "repaired", dict(t, quote=best[0][:300])
    return "rejected", t


def extract_window(llm, window, cache_dir, stats, on_wait=None, doc_name="", domain="general"):
    """One model call per window. Results are cached on disk so reruns are free."""
    prompt = (EXTRACT_PROMPT + DOMAINS.get(domain, "") + "\nDOCUMENT: %s\nTEXT:\n" % doc_name + window["text"])
    key = hashlib.sha1((default_model("extract") + prompt).encode("utf-8")).hexdigest()
    cache = Path(cache_dir) / (key + ".txt")
    if cache.exists():
        raw = cache.read_text(encoding="utf-8")
        stats["cache_hits"] += 1
    else:
        raw = text_of(with_retry(lambda: llm.invoke(prompt), on_wait=on_wait))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(raw, encoding="utf-8")
        stats["calls"] += 1
    triples = parse_triples(raw, window["pages"][0], set(window["pages"]))
    if not triples and not re.search(r'"triples"\s*:\s*\[\s*\]', raw):
        stats["failed_windows"] += 1
    return triples


def build_graph(paths, max_pages=None, progress=None, llm=None, store_dir=STORE_DIR, domain="general", verify=True):
    """Build and save the knowledge graph for the given PDF paths. Returns (graph, stats)."""
    kg = KnowledgeGraph()
    stats = {"calls": 0, "cache_hits": 0, "failed_windows": 0, "triples": 0, "waits": 0, "rejected": 0, "repaired": 0}
    work = []
    for p in paths:
        pages, read_path = read_pages(Path(p), max_pages)
        sid = kg.add_source(Path(p).name, str(read_path))
        for no, text in pages:
            kg.add_page_text(sid, no, text)
        work += [(sid, Path(p).stem.replace("_", " "), w) for w in make_windows(pages)]
    if not work:
        return kg, stats
    llm = llm or get_llm(0.0, kind="extract")
    cache_dir = Path(store_dir) / "cache"

    def on_wait(sec):
        stats["waits"] += 1
        if progress:
            progress(None, "Rate limit reached, waiting %d s ..." % sec)

    for i, (sid, doc_name, w) in enumerate(work):
        for t in extract_window(llm, w, cache_dir, stats, on_wait, doc_name, domain):
            if verify:
                status, t = verify_triple(t, kg.get_page(sid, t["page"]))
                if status == "rejected":
                    stats["rejected"] += 1
                    continue
                if status == "repaired":
                    stats["repaired"] += 1
            if kg.add_triple(t["subject"], t["subject_type"], t["relation"], t["object"],
                             t["object_type"], sid, t["page"], t["quote"]):
                stats["triples"] += 1
        if progress:
            progress((i + 1) / len(work), "Reading section %d of %d" % (i + 1, len(work)))
    kg.save(store_dir)
    return kg, stats
