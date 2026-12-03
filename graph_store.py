"""In-memory knowledge graph (networkx) with entity merging, search, paths, and JSON persistence."""
import difflib
import json
import re
from collections import Counter
from pathlib import Path

import networkx as nx

_ARTICLES = ("the", "a", "an")
_ACRO_SKIP = {"of", "and", "the", "for", "in", "on", "to", "a", "an"}


def _singular(w):
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def norm(s):
    """Normalise a name so spelling variants map to the same key."""
    words = re.sub(r"[^a-z0-9]+", " ", str(s).lower()).split()
    if words and words[0] in _ARTICLES:
        words = words[1:]
    return " ".join(_singular(w) for w in words)


def acro(name):
    words = [w for w in re.split(r"[^a-z0-9]+", str(name).lower()) if w and w not in _ACRO_SKIP]
    return "".join(w[0] for w in words) if len(words) >= 2 else ""


def norm_rel(r):
    return re.sub(r"[^a-z0-9]+", "_", str(r or "").lower()).strip("_")[:40]


class KnowledgeGraph:
    def __init__(self):
        self.g = nx.MultiDiGraph()
        self.sources = {}   # "S1" -> {"name": ..., "pdf_path": ...}
        self.pages = {}     # "S1|12" -> page text
        self._acro = {}     # acronym -> node key

    # ---------------------------------------------------------------- sources and pages
    def add_source(self, name, pdf_path):
        for sid, s in self.sources.items():
            if s["name"] == name:
                s["pdf_path"] = pdf_path
                return sid
        sid = "S%d" % (len(self.sources) + 1)
        self.sources[sid] = {"name": name, "pdf_path": pdf_path}
        return sid

    def source_by_ref(self, ref):
        ref = str(ref).strip()
        if ref.upper() in self.sources:
            return ref.upper()
        for sid, s in self.sources.items():
            if ref.lower() in s["name"].lower():
                return sid
        return None

    def add_page_text(self, sid, page, text):
        self.pages["%s|%d" % (sid, page)] = text

    def get_page(self, sid, page):
        return self.pages.get("%s|%d" % (sid, int(page)), "")

    # ---------------------------------------------------------------- nodes and edges
    def label(self, n):
        d = self.g.nodes[n]
        short = [a for a in d.get("aliases", []) if " " not in a and len(a) <= 8]
        if short and short[0].lower() != d["name"].lower():
            return "%s (%s)" % (d["name"], short[0])
        return d["name"]

    def _touch(self, key, name, etype):
        d = self.g.nodes[key]
        if name != d["name"] and name not in d["aliases"] and len(d["aliases"]) < 6:
            d["aliases"].append(name)
        if d["type"] in ("", "Other") and etype and etype != "Other":
            d["type"] = etype

    def _find_or_create(self, name, etype):
        name = str(name).strip()
        key = norm(name)
        if not key:
            return None
        if key in self.g:
            self._touch(key, name, etype)
            return key
        if " " not in key and key in self._acro:            # "RAG" -> "Retrieval Augmented Generation"
            k2 = self._acro[key]
            self._touch(k2, name, etype)
            return k2
        a = acro(name)
        if a and a in self.g:                                # long name arrives after its acronym
            self._touch(a, name, etype)
            return a
        if len(key) >= 6 and not re.search(r"\d", key):      # near-duplicate spellings (never for codes with digits)
            near = difflib.get_close_matches(
                key, [k for k in self.g.nodes if not k.startswith("value::")], n=1, cutoff=0.93)
            if near:
                self._touch(near[0], name, etype)
                return near[0]
        self.g.add_node(key, name=name, type=etype or "Other", aliases=[])
        if a:
            self._acro.setdefault(a, key)
        return key

    def add_triple(self, subj, stype, rel, obj, otype, sid, page, quote=""):
        rel = norm_rel(rel)
        s = self._find_or_create(subj, stype)
        if s is None or not rel:
            return False
        if str(otype or "").lower() == "value":              # numbers belong to one subject, never merged
            o = "value::%s::%s::%s" % (s, rel, norm(obj))
            if o not in self.g:
                self.g.add_node(o, name=str(obj).strip(), type="Value", aliases=[])
        else:
            o = self._find_or_create(obj, otype)
        if o is None or o == s:
            return False
        ev = {"sid": sid, "page": int(page), "quote": quote or ""}
        if self.g.has_edge(s, o, key=rel):
            evs = self.g[s][o][rel]["evidence"]
            if not any(e["sid"] == sid and e["page"] == ev["page"] for e in evs):
                evs.append(ev)
        else:
            self.g.add_edge(s, o, key=rel, relation=rel, evidence=[ev])
        return True

    # ---------------------------------------------------------------- queries
    def search_entities(self, query, limit=8):
        qk = norm(query)
        qt = set(qk.split())
        out = []
        for n, d in self.g.nodes(data=True):
            if d["type"] == "Value":
                continue
            best = 0
            for nm in [d["name"]] + d.get("aliases", []):
                k = norm(nm)
                if not k:
                    continue
                if k == qk:
                    sc = 100
                elif len(qk) >= 3 and (qk in k or k in qk):
                    sc = 70 * min(len(k), len(qk)) / max(len(k), len(qk)) + 25
                else:
                    kt = set(k.split())
                    sc = 60 * len(qt & kt) / max(1, len(qt | kt))
                sc = max(sc, 50 * difflib.SequenceMatcher(None, qk, k).ratio())
                best = max(best, sc)
            if best >= 30:
                out.append((best, n))
        out.sort(key=lambda x: (-x[0], -self.g.degree(x[1])))
        return out[:limit]

    def resolve(self, entity, min_score=45):
        hits = self.search_entities(entity, 1)
        return hits[0][1] if hits and hits[0][0] >= min_score else None

    def facts_for(self, n, relation=None):
        rows = [(u, k, v, d["evidence"]) for u, v, k, d in self.g.out_edges(n, keys=True, data=True)]
        rows += [(u, k, v, d["evidence"]) for u, v, k, d in self.g.in_edges(n, keys=True, data=True)]
        rel = norm_rel(relation)
        if rel:
            rows = [r for r in rows if rel in r[1]]
        return sorted(rows, key=lambda r: (r[1], r[0], r[2]))

    def path_facts(self, a, b, cutoff=6):
        U = self.g.to_undirected()
        try:
            nodes = nx.shortest_path(U, a, b)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        if len(nodes) - 1 > cutoff:
            return None
        rows = []
        for x, y in zip(nodes, nodes[1:]):
            if self.g.has_edge(x, y):
                k = next(iter(self.g[x][y]))
                rows.append((x, k, y, self.g[x][y][k]["evidence"]))
            else:
                k = next(iter(self.g[y][x]))
                rows.append((y, k, x, self.g[y][x][k]["evidence"]))
        return rows

    def fmt_fact(self, row, with_quote=False):
        u, rel, v, evs = row
        seen, cites = set(), []
        for e in evs:
            c = "[%s p.%d]" % (e["sid"], e["page"])
            if c not in seen:
                seen.add(c)
                cites.append(c)
        line = "%s --%s--> %s %s" % (self.label(u), rel, self.label(v), " ".join(cites[:3]))
        if with_quote:
            q = next((e["quote"] for e in evs if e.get("quote")), "")
            if q:
                line += ' | "%s"' % q[:110]
        return line

    def doc_summary(self):
        """Per document: source id, name, number of stored pages, number of facts."""
        rows = []
        for sid, src in self.sources.items():
            pages = sum(1 for k in self.pages if k.startswith(sid + "|"))
            facts = sum(1 for _, _, _, d in self.g.edges(keys=True, data=True) if any(e["sid"] == sid for e in d["evidence"]))
            rows.append((sid, src["name"], pages, facts))
        return rows

    def facts_from_source(self, sid):
        """All facts that have evidence in one document, ordered by page."""
        rows = []
        for u, v, k, d in self.g.edges(keys=True, data=True):
            pages = sorted(e["page"] for e in d["evidence"] if e["sid"] == sid)
            if pages:
                rows.append((pages[0], u, k, v, d["evidence"]))
        rows.sort(key=lambda r: (r[0], r[2], r[1]))
        return [(u, k, v, ev) for _, u, k, v, ev in rows]

    def search_facts(self, topic):
        """Facts mentioning a topic anywhere (names, relation, or quote), grouped by document."""
        stems = []
        for t in re.findall(r"[a-z0-9]+", topic.lower()):
            if len(t) > 1:
                stems.append(t[:7] if len(t) > 7 else t)
        if not stems:
            return {}
        entries = []
        for u, v, k, d in self.g.edges(keys=True, data=True):
            blob = " ".join([self.g.nodes[u]["name"], k, self.g.nodes[v]["name"]] + [e.get("quote", "") for e in d["evidence"]]).lower()
            entries.append(((u, k, v, d["evidence"]), blob))
        hits = [r for r, b in entries if all(st in b for st in stems)] or [r for r, b in entries if any(st in b for st in stems)]
        grouped = {}
        for row in hits:
            for sid in dict.fromkeys(e["sid"] for e in row[3]):
                grouped.setdefault(sid, []).append(row)
        return grouped

    RULE_RELATIONS = {"has_rule", "requires", "has_requirement", "defined_as", "applies_when", "excludes", "must", "should",
                      "applies_to", "refines", "requires_evidence"}

    def rules_and_requirements(self):
        """Every rule, requirement, and definition in the graph, ordered by document."""
        rows = []
        for u, v, k, d in self.g.edges(keys=True, data=True):
            types = (self.g.nodes[u]["type"], self.g.nodes[v]["type"])
            if k in self.RULE_RELATIONS or "Rule" in types or "Requirement" in types:
                rows.append((u, k, v, d["evidence"]))
        rows.sort(key=lambda r: ((r[3][0]["sid"], r[3][0]["page"]) if r[3] else ("", 0), r[1], r[0]))
        return rows

    def search_text(self, query, limit=5):
        toks = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 1]
        if not toks:
            return []
        scored = []
        for key, text in self.pages.items():
            low = text.lower()
            hit = [t for t in toks if t in low]
            if not hit:
                continue
            sc = len(hit) + (2 if query.lower() in low else 0)
            i = low.find(hit[0])
            snippet = re.sub(r"\s+", " ", text[max(0, i - 100): i + 220])
            sid, page = key.split("|")
            scored.append((sc, sid, int(page), snippet))
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        return scored[:limit]

    def overview(self):
        ents = [n for n, d in self.g.nodes(data=True) if d["type"] != "Value"]
        top = sorted(ents, key=lambda n: -self.g.degree(n))[:10]
        H = nx.Graph()
        for u, v in self.g.edges():
            if self.g.nodes[u]["type"] != "Value" and self.g.nodes[v]["type"] != "Value":
                H.add_edge(u, v)
        comms = []
        if H.number_of_edges():
            groups = nx.algorithms.community.greedy_modularity_communities(H)
            for grp in sorted(groups, key=len, reverse=True)[:6]:
                comms.append(sorted(grp, key=lambda n: -self.g.degree(n))[:6])
        return {"stats": self.stats(), "top": top, "communities": comms, "relations": self.relation_counts()[:10]}

    def stats(self):
        return {"entities": sum(1 for _, d in self.g.nodes(data=True) if d["type"] != "Value"),
                "values": sum(1 for _, d in self.g.nodes(data=True) if d["type"] == "Value"),
                "facts": self.g.number_of_edges(), "sources": len(self.sources), "pages": len(self.pages)}

    def relation_counts(self):
        c = Counter(k for _, _, k in self.g.edges(keys=True))
        return [{"relation": r, "count": n} for r, n in c.most_common()]

    def to_dot(self, max_nodes=30):
        keep = [n for n, _ in sorted(self.g.degree, key=lambda x: -x[1])[:max_nodes]]
        ids = {n: "n%d" % i for i, n in enumerate(keep)}
        q = lambda s: str(s).replace("\\", "\\\\").replace('"', '\\"')
        lines = ["digraph G {", "rankdir=LR;",
                 'node [shape=box, style="rounded,filled", fillcolor="#eef2f7", fontname="Helvetica"];',
                 'edge [fontname="Helvetica", fontsize=10];']
        for n in keep:
            fill = "#fdf1e8" if self.g.nodes[n]["type"] == "Value" else "#eef2f7"
            lines.append('%s [label="%s", fillcolor="%s"];' % (ids[n], q(self.g.nodes[n]["name"]), fill))
        for u, v, k in self.g.edges(keys=True):
            if u in ids and v in ids:
                lines.append('%s -> %s [label="%s"];' % (ids[u], ids[v], q(k)))
        lines.append("}")
        return "\n".join(lines)

    # ---------------------------------------------------------------- persistence
    def save(self, folder="kg_store"):
        Path(folder).mkdir(parents=True, exist_ok=True)
        data = {
            "nodes": {n: d for n, d in self.g.nodes(data=True)},
            "edges": [{"u": u, "v": v, "rel": k, "evidence": d["evidence"]} for u, v, k, d in self.g.edges(keys=True, data=True)],
            "sources": self.sources, "pages": self.pages,
        }
        (Path(folder) / "graph.json").write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, folder="kg_store"):
        p = Path(folder) / "graph.json"
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        kg = cls()
        for n, d in data["nodes"].items():
            kg.g.add_node(n, **d)
            a = acro(d["name"])
            if a:
                kg._acro.setdefault(a, n)
        for e in data["edges"]:
            kg.g.add_edge(e["u"], e["v"], key=e["rel"], relation=e["rel"], evidence=e["evidence"])
        kg.sources, kg.pages = data["sources"], data["pages"]
        return kg
