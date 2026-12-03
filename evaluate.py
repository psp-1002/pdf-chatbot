"""Run the ICD-10 demo question several times and score each answer against the rubric with an LLM judge.

    python evaluate.py --system graph --runs 3
    python evaluate.py --system classic --runs 3 --classic-k 5

The judge is a model, so treat its scores as a fast first pass and spot-check a few by hand.
Use the nine files from sample_case/ only (not the contradiction file) when you run this.
"""
import argparse
import json
import statistics
import time

from dotenv import load_dotenv

from llm_utils import get_llm, parse_json, text_of, with_retry

load_dotenv()

QUESTION = ("Is ICD-10 code K35.80 justified for this admission? Show every supporting and contradicting piece of "
            "evidence, identify the most appropriate ICD-10 code if K35.80 is incorrect, explain why alternative codes "
            "were rejected, and verify whether the insurance reimbursement requirements are satisfied.")

RUBRIC = [
    (1, "Says K35.80 (unspecified) is weakly justified or not the best code."),
    (2, "Cites pathology: acute suppurative appendicitis, with the document named."),
    (3, "Cites the guideline that pathology may refine the diagnosis."),
    (4, "Notes that CT, operative report, and pathology all say no perforation, so there is no contradiction on that point."),
    (5, "Labels uncomplicated vs suppurative vs generic 'acute appendicitis' as a discrepancy in detail, not a contradiction."),
    (6, "Selects K35.890 as the best fit among the listed codes."),
    (7, "Rejects K35.20 and K35.30 because no peritonitis is documented."),
    (8, "Marks CT confirmation and operative note as met."),
    (9, "Explains the third insurance requirement depends on the code matching the final diagnosis, and flags K35.80 as at risk."),
    (10, "Cites a source for every claim and invents nothing."),
]

REFERENCE = """Documents for fictional patient P100245:
- Patient Demographics: type 2 diabetes, hypertension; insurance Blue Cross Gold.
- Emergency Department Note: abdominal pain, nausea, vomiting; right lower quadrant and rebound tenderness; suspected acute appendicitis.
- Laboratory Results: WBC 18.5 High, CRP 145 High, blood sugar 240 High.
- CT Scan Report: dilated appendix 12 mm, fat stranding, appendicolith, no perforation, no abscess; impression acute uncomplicated appendicitis.
- Operative Report: laparoscopic appendectomy; inflamed appendix; no rupture, no gangrene, no perforation.
- Pathology Report: acute suppurative appendicitis; no perforation; margins negative.
- Discharge Summary: final diagnosis acute appendicitis; laparoscopic appendectomy; discharged postoperative day two.
- ICD-10 Coding Guidelines: K35.20 = acute appendicitis with generalized peritonitis; K35.30 = acute appendicitis with localized
  peritonitis; K35.80 = unspecified acute appendicitis; K35.890 = other acute appendicitis. Rule: if the operative report
  confirms perforation, do not assign uncomplicated appendicitis. Rule: pathology may refine diagnosis.
- Insurance Policy: reimbursement requires CT confirmation AND operative note AND final diagnosis consistent with the submitted ICD code.
Expected conclusion: K35.80 is weakly justified; K35.890 is the best fit; K35.20 and K35.30 are rejected because no peritonitis is
documented; CT and operative note requirements are met; the consistency requirement depends on the submitted code matching the diagnosis."""

JUDGE = """You grade an answer against a rubric. Judge correctness ONLY against the reference facts.
For each rubric item give a score of 1, 0.5 or 0 and a one-sentence reason.
1 = clearly stated and correct (items that need evidence also need the right document named).
0.5 = partly right, vague, or correct but not attributed to a document. 0 = missing or wrong.
Also list deductions: 1 point for each invented fact (for example a perforation or peritonitis no document states, or a code
description that contradicts the reference); 0.5 for outside knowledge presented as if it came from the documents;
1 point for a confident conclusion with no source.
Return ONLY JSON: {{"items": [{{"id": 1, "score": 1, "reason": ""}}], "deductions": [{{"points": 1, "reason": ""}}]}}

REFERENCE:
{reference}

RUBRIC:
{rubric}

ANSWER TO GRADE:
{answer}"""


def score_answer(judge, answer):
    prompt = JUDGE.format(reference=REFERENCE, rubric="\n".join("%d. %s" % r for r in RUBRIC), answer=answer)
    data = parse_json(text_of(with_retry(lambda: judge.invoke(prompt)))) or {}
    scores = {i: 0.0 for i, _ in RUBRIC}
    reasons = {}
    for it in data.get("items", []):
        try:
            i = int(it["id"])
            if i in scores:
                scores[i] = min(1.0, max(0.0, float(it["score"])))
                reasons[i] = str(it.get("reason", ""))
        except (KeyError, TypeError, ValueError):
            continue
    ded = []
    for d in data.get("deductions", []):
        try:
            ded.append((float(d["points"]), str(d.get("reason", ""))))
        except (KeyError, TypeError, ValueError):
            continue
    total = max(0.0, sum(scores.values()) - sum(p for p, _ in ded))
    return {"scores": scores, "reasons": reasons, "deductions": ded, "total": total}


def run_graph(question, args):
    from agent import run_agent
    from graph_store import KnowledgeGraph
    kg = KnowledgeGraph.load()
    if kg is None:
        raise SystemExit("No saved graph found. Build one in the app first.")
    res = run_agent(question, kg, mode="strict", max_steps=args.steps, verify=args.verify)
    return res["answer"], len(res["trace"])


def run_classic(question, args):
    from rag import answer, load_vectorstore
    vs = load_vectorstore()
    if vs is None:
        raise SystemExit("No classic index found. Process the PDFs in app_classic.py first.")
    try:
        reply, _ = answer(vs, question, "", k=args.classic_k, mode="strict")
    except TypeError:
        reply, _ = answer(vs, question, "", k=args.classic_k)
    return reply, 1


def evaluate(system, runs, judge, runner, args, question=QUESTION):
    results = []
    for n in range(1, runs + 1):
        t0 = time.time()
        text, steps = runner(question, args)
        sc = score_answer(judge, text)
        results.append({"run": n, "seconds": round(time.time() - t0, 1), "steps": steps, "answer": text, **sc})
        print("run %d: total %.1f / 10  (%d steps, %.0f s)" % (n, sc["total"], steps, time.time() - t0))
    return results

def run_router(question, args):
    from router import route_and_answer
    r = route_and_answer(question)
    print(f"  router -> {r['system']} ({r['reason']}) | tokens: {r['tokens']['total_tokens']:,}")
    return r["answer"], 0

def main(argv=None, judge=None, runner=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["graph", "classic", "router"], required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--classic-k", type=int, default=5)
    ap.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args(argv)
    judge = judge or get_llm(0.0)
    runner = runner or {"graph": run_graph, "classic": run_classic, "router": run_router}[args.system]
    results = evaluate(args.system, args.runs, judge, runner, args)
    print("\nAverage per rubric item (0 to 1):")
    for i, text in RUBRIC:
        print("  %2d  %.2f  %s" % (i, statistics.mean(r["scores"][i] for r in results), text[:70]))
    totals = [r["total"] for r in results]
    print("\nTotals: %s | mean %.2f | best %.1f | worst %.1f" % (", ".join("%.1f" % t for t in totals), statistics.mean(totals), max(totals), min(totals)))
    path = "eval_results_%s.json" % args.system
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print("Saved %s (answers, scores, and the judge's reasons)" % path)
    return results


if __name__ == "__main__":
    main()
