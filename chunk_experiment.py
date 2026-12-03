"""Chunk-size and top-k experiment for the classic RAG pipeline (retrieval only, no chat-model calls).

For every question we list the passages that MUST be in the retrieved context (file + phrase).
For each chunk size and k we measure how many of those passages the top-k chunks actually contain.

    python chunk_experiment.py --pdfs sample_case --dry-run              # chunk counts and API cost, no calls
    python chunk_experiment.py --pdfs sample_case --embedder tfidf       # offline keyword baseline, no API calls
    python chunk_experiment.py --pdfs sample_case --embedder gemini      # real embeddings (uses embedding quota)

Use --questions your_questions.json to test your own documents (same format as chunk_questions_sample.json).
"""
import argparse
import csv
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

try:
    from llm_utils import with_retry
except ImportError:                                   # standalone fallback: wait a minute on a rate limit
    def with_retry(fn, tries=5, on_wait=None):
        for n in range(tries):
            try:
                return fn()
            except Exception as e:
                if n == tries - 1 or not ("429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)):
                    raise
                time.sleep(60)


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


# ------------------------------------------------------------------ data
def load_pages(folder, max_pages=None):
    pages = []
    for p in sorted(Path(folder).glob("*.pdf")):
        reader = PdfReader(str(p))
        n = len(reader.pages) if not max_pages else min(max_pages, len(reader.pages))
        for i in range(n):
            text = (reader.pages[i].extract_text() or "").strip()
            if text:
                pages.append({"file": p.name, "page": i + 1, "text": text})
    return pages


def make_chunks(pages, size, overlap):
    """Same splitter as the classic app. Each page is split on its own, so chunks never cross pages."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    out = []
    for pg in pages:
        for t in splitter.split_text(pg["text"]):
            if t.strip():
                out.append({"file": pg["file"], "page": pg["page"], "text": t})
    return out


def check_questions(pages, questions):
    """Every required phrase must exist somewhere in its document, otherwise the question is mis-written."""
    by_file = defaultdict(str)
    for pg in pages:
        by_file[pg["file"]] += " " + norm(pg["text"])
    problems = []
    for q in questions:
        for fsub, phrase in q["needs"]:
            files = [f for f in by_file if fsub.lower() in f.lower()]
            if not files:
                problems.append("%s: no file matches '%s'" % (q["id"], fsub))
            elif not any(norm(phrase) in by_file[f] for f in files):
                problems.append("%s: phrase '%s' not found in %s" % (q["id"], phrase, files[0]))
    return problems


def found_in(chunk, need):
    fsub, phrase = need
    return fsub.lower() in chunk["file"].lower() and norm(phrase) in norm(chunk["text"])


# ------------------------------------------------------------------ rankers
def tokens(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def tfidf_rank(chunks, questions):
    """Offline keyword baseline (no API). Ranks chunks for each question by TF-IDF cosine similarity."""
    docs = [tokens(c["text"]) for c in chunks]
    n = len(docs)
    df = Counter(t for d in docs for t in set(d))
    idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}

    def vec(toks):
        tf = Counter(toks)
        v = {t: (1 + math.log(c)) * idf[t] for t, c in tf.items() if t in idf}
        length = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / length for t, x in v.items()}

    dv = [vec(d) for d in docs]
    ranked = []
    for q in questions:
        qv = vec(tokens(q["question"]))
        sims = [sum(w * d.get(t, 0.0) for t, w in qv.items()) for d in dv]
        ranked.append(sorted(range(n), key=lambda i: -sims[i]))
    return ranked


class GeminiEmbedder:
    """Gemini embeddings with an on-disk cache, so repeated runs and repeated texts cost nothing."""

    def __init__(self, cache_path="chunk_exp_cache.json", client=None, model=None, batch=90):
        self.cache_path, self.batch, self.calls = cache_path, batch, 0
        if model is None:
            try:
                from rag import EMBED_MODEL as model
            except Exception:
                model = "gemini-embedding-001"
        self.model = model
        self._client = client
        p = Path(cache_path)
        self.cache = json.loads(p.read_text()) if p.exists() else {}

    def key(self, kind, text):
        return hashlib.sha1(("%s|%s|%s" % (self.model, kind, text)).encode("utf-8")).hexdigest()

    def client(self):
        if self._client is None:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            self._client = GoogleGenerativeAIEmbeddings(model=self.model)
        return self._client

    def missing(self, chunk_texts, question_texts):
        need = [t for t in dict.fromkeys(chunk_texts) if self.key("d", t) not in self.cache]
        need_q = [t for t in dict.fromkeys(question_texts) if self.key("q", t) not in self.cache]
        return need, need_q

    def _save(self):
        Path(self.cache_path).write_text(json.dumps(self.cache))

    def vectors(self, chunk_texts, question_texts):
        import numpy as np
        need, need_q = self.missing(chunk_texts, question_texts)
        for i in range(0, len(need), self.batch):
            batch, t0 = need[i: i + self.batch], time.time()
            vecs = with_retry(lambda: self.client().embed_documents(batch))
            self.calls += len(batch)
            for t, v in zip(batch, vecs):
                self.cache[self.key("d", t)] = [round(x, 6) for x in v]
            self._save()
            if i + self.batch < len(need):                       # stay under about 100 requests per minute
                time.sleep(max(0.0, 61 - (time.time() - t0)))
        for t in need_q:
            v = with_retry(lambda: self.client().embed_query(t))
            self.calls += 1
            self.cache[self.key("q", t)] = [round(x, 6) for x in v]
        if need_q:
            self._save()
        C = np.array([self.cache[self.key("d", t)] for t in chunk_texts], dtype=float)
        Q = np.array([self.cache[self.key("q", t)] for t in question_texts], dtype=float)
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
        Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12
        return C, Q


def embedding_rank(embedder):
    def rank(chunks, questions):
        import numpy as np
        C, Q = embedder.vectors([c["text"] for c in chunks], [q["question"] for q in questions])
        return [list(np.argsort(-s, kind="stable")) for s in Q @ C.T]
    return rank


# ------------------------------------------------------------------ evaluation
def run_experiment(pages, questions, sizes, ks, ratio, ranker):
    summary, rows = [], []
    for size in sizes:
        overlap = int(round(size * ratio))
        chunks = make_chunks(pages, size, overlap)
        ranked = ranker(chunks, questions)
        intact = lost = 0
        for q in questions:
            for need in q["needs"]:
                if any(found_in(c, need) for c in chunks):
                    intact += 1
                else:
                    lost += 1
        summary.append({"size": size, "overlap": overlap, "chunks": len(chunks),
                        "avg_chars": round(sum(len(c["text"]) for c in chunks) / max(1, len(chunks))),
                        "lost_to_boundaries": lost, "items": intact + lost})
        for k in ks:
            acc = defaultdict(lambda: {"items": 0, "found": 0, "hits": 0, "nq": 0, "ctx": 0})
            for q, order in zip(questions, ranked):
                top = [chunks[i] for i in order[:k]]
                got = [any(found_in(c, need) for c in top) for need in q["needs"]]
                for g in (q["group"], "ALL"):
                    a = acc[g]
                    a["items"] += len(got); a["found"] += sum(got); a["hits"] += all(got); a["nq"] += 1
                    a["ctx"] += sum(len(c["text"]) for c in top)
            for g, a in acc.items():
                rows.append({"size": size, "k": k, "group": g, "questions": a["nq"], "items": a["items"],
                             "recall": round(100 * a["found"] / a["items"], 1), "full_answer_questions": a["hits"],
                             "avg_context_chars": round(a["ctx"] / a["nq"]), "chunks_in_index": len(chunks),
                             "reads_everything": k >= len(chunks)})
    return summary, rows


def grid(rows, sizes, ks, group, metric):
    lines = ["  chunk size | " + " | ".join("k=%-6d" % k for k in ks), "  -----------+-" + "-+-".join("--------" for _ in ks)]
    for s in sizes:
        cells = []
        for k in ks:
            r = next(x for x in rows if x["size"] == s and x["k"] == k and x["group"] == group)
            star = "*" if r["reads_everything"] else " "
            cells.append(("%5.1f%%%s" % (r["recall"], star)) if metric == "recall" else ("%2d/%-3d%s" % (r["full_answer_questions"], r["questions"], star)))
        lines.append("  %10d | %s" % (s, " | ".join("%-8s" % c for c in cells)))
    return "\n".join(lines)


PAGES_FOR_REPORT = []


def report(summary, rows, sizes, ks, groups):
    print("\n=== How each chunk size splits the documents ===")
    print("  size  overlap  chunks  avg chars  required passages cut by chunk boundaries")
    for s in summary:
        print("  %4d  %7d  %6d  %9d  %d of %d" % (s["size"], s["overlap"], s["chunks"], s["avg_chars"], s["lost_to_boundaries"], s["items"]))
    if len({s["chunks"] for s in summary}) == 1:
        print("  NOTE: every size gives the same number of chunks, so these documents are shorter than the smallest size.")
        print("        The results cannot tell the sizes apart. Test longer documents to see a difference.")
    print("\n=== Recall: share of required passages found in the top-k chunks (higher is better) ===")
    print("--- all questions ---\n" + grid(rows, sizes, ks, "ALL", "recall"))
    for g in groups:
        print("--- %s ---\n%s" % (g, grid(rows, sizes, ks, g, "recall")))
    print("\n=== Questions where EVERY required passage was retrieved ===\n" + grid(rows, sizes, ks, "ALL", "hits"))
    print("  * = k is at least the number of chunks, so the retriever returns EVERYTHING. Recall is 100% by construction,")
    print("      which is reading the whole collection, not retrieval.")
    allrows = [r for r in rows if r["group"] == "ALL"]
    real = [r for r in allrows if not r["reads_everything"]]
    if not real:
        print("\nEvery setting reads the whole collection. Use longer documents to compare chunk sizes.")
        return
    best = max(r["recall"] for r in real)
    top = sorted([r for r in real if r["recall"] == best], key=lambda r: (r["avg_context_chars"], r["k"], r["size"]))
    print("\n=== Best recall from real retrieval (not counting * settings): %.1f%% ===" % best)
    for r in top[:5]:
        print("  size %d, k=%d  ->  about %d characters sent to the model per question" % (r["size"], r["k"], r["avg_context_chars"]))
    cheap = [r for r in real if r["recall"] >= 0.9 * best]
    r = min(cheap, key=lambda r: r["avg_context_chars"])
    print("Cheapest setting within 90%% of that: size %d, k=%d (%.1f%% recall, about %d characters)" % (r["size"], r["k"], r["recall"], r["avg_context_chars"]))
    print("Compare with reading everything: about %d characters per question." % round(sum(len(p["text"]) for p in PAGES_FOR_REPORT)))


def main(argv=None, embedder=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdfs", default="sample_case")
    ap.add_argument("--questions", default=str(Path(__file__).with_name("chunk_questions_sample.json")))
    ap.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 1500, 2000])
    ap.add_argument("--ks", type=int, nargs="+", default=[3, 5, 12])
    ap.add_argument("--overlap-ratio", type=float, default=0.133, help="overlap as a share of chunk size (200/1500 = 0.133)")
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--embedder", choices=["tfidf", "gemini"], default="tfidf")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="chunk_exp_results")
    args = ap.parse_args(argv)

    pages = load_pages(args.pdfs, args.max_pages)
    if not pages:
        raise SystemExit("No readable PDF text found in '%s'." % args.pdfs)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    problems = check_questions(pages, questions)
    if problems:
        raise SystemExit("Fix these questions first (a required phrase is not in the documents):\n  " + "\n  ".join(problems))
    groups = list(dict.fromkeys(q["group"] for q in questions))
    print("%d pages from %d PDFs, %d questions, %d required passages" % (
        len(pages), len({p["file"] for p in pages}), len(questions), sum(len(q["needs"]) for q in questions)))

    if args.embedder == "gemini":
        embedder = embedder or GeminiEmbedder()
        texts = [c["text"] for s in args.sizes for c in make_chunks(pages, s, int(round(s * args.overlap_ratio)))]
        need, need_q = embedder.missing(texts, [q["question"] for q in questions])
        print("Embedding requests needed (not already cached): %d chunks + %d questions" % (len(need), len(need_q)))
        if args.dry_run:
            print("Free tier allows about 100 embedding requests per minute, so this takes about %d minute(s)." % max(1, math.ceil((len(need) + len(need_q)) / 90)))
        ranker = embedding_rank(embedder)
    else:
        ranker = tfidf_rank

    if args.dry_run:
        for s in args.sizes:
            ch = make_chunks(pages, s, int(round(s * args.overlap_ratio)))
            print("  size %4d: %d chunks, average %d characters" % (s, len(ch), sum(len(c["text"]) for c in ch) / max(1, len(ch))))
        return None

    summary, rows = run_experiment(pages, questions, args.sizes, args.ks, args.overlap_ratio, ranker)
    PAGES_FOR_REPORT[:] = pages
    report(summary, rows, args.sizes, args.ks, groups)
    with open(args.out + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    Path(args.out + ".json").write_text(json.dumps({"chunking": summary, "results": rows}, indent=2), encoding="utf-8")
    print("\nSaved %s.csv and %s.json" % (args.out, args.out))
    return summary, rows


if __name__ == "__main__":
    main()
