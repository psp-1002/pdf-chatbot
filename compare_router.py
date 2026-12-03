"""compare_router.py - measure how many tokens the router saves on a MIX of questions.

For every question it records:
  - where the router sent it, and whether that matches the expected label
  - tokens the router actually used
  - tokens "always classic" would use (measured)
  - tokens "always graph" would use (measured, or a fixed estimate with --assume-graph)

Usage:
  python compare_router.py                         # built-in questions, measures everything
  python compare_router.py --assume-graph 28077    # cheaper: don't re-run the graph baseline
  python compare_router.py --questions my_qs.json  # your own list: [{"q": "...", "expected": "classic"}, ...]
"""
import argparse
import json
import time

from langchain_core.callbacks import get_usage_metadata_callback

from rag import answer as classic_answer, load_vectorstore
from router import route_and_answer, run_graph, _tokens

# expected = which system SHOULD handle it ("classic" = one passage, "graph" = needs linking)
DEFAULT_QUESTIONS = [
    {"q": "What was the final diagnosis on the discharge summary?", "expected": "classic"},
    {"q": "What did the CT scan impression say?", "expected": "classic"},
    {"q": "What procedure was performed on the patient?", "expected": "classic"},
    {"q": "How old is the patient?", "expected": "classic"},
    {"q": "What do the laboratory results show?", "expected": "classic"},
    {"q": "What does the insurance policy require?", "expected": "classic"},
    {"q": "Which documents mention perforation, and do they agree?", "expected": "graph"},
    {"q": "Does the pathology report contradict the discharge summary?", "expected": "graph"},
    {"q": "Are all the insurance reimbursement requirements satisfied for this claim?", "expected": "graph"},
    {"q": "Is ICD-10 code K35.80 justified for this admission? Show every supporting and "
          "contradicting piece of evidence, identify the most appropriate ICD-10 code if K35.80 "
          "is incorrect, explain why alternative codes were rejected, and verify whether the "
          "insurance reimbursement requirements are satisfied.", "expected": "graph"},
]


def measure(fn):
    """Run fn() and return (result, tokens used)."""
    with get_usage_metadata_callback() as cb:
        out = fn()
    return out, _tokens(cb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", help="JSON file: list of {q, expected}")
    ap.add_argument("--assume-graph", type=int, default=0,
                    help="use this token count for 'always graph' instead of running it")
    ap.add_argument("--pause", type=float, default=5, help="seconds between questions (free-tier limits)")
    args = ap.parse_args()

    questions = json.load(open(args.questions)) if args.questions else DEFAULT_QUESTIONS
    vs = load_vectorstore()
    if vs is None:
        raise SystemExit("No classic index found. Process the PDFs in app_classic.py first.")

    rows = []
    for i, item in enumerate(questions, 1):
        q, expected = item["q"], item.get("expected")
        print(f"[{i}/{len(questions)}] {q[:70]}...")

        r = route_and_answer(q, vs=vs)
        router_tok = r["tokens"]["total_tokens"]
        used = r["system"]

        # baseline 1: always classic (cheap, always measured)
        if used == "classic":
            classic_tok = r["tokens"]["classic_tokens"]  # router already ran exactly this
        else:
            _, classic_tok = measure(lambda: classic_answer(vs, q, ""))

        # baseline 2: always graph (expensive)
        if args.assume_graph:
            graph_tok = args.assume_graph
        elif r["tokens"]["graph_tokens"]:
            graph_tok = r["tokens"]["graph_tokens"]  # router already ran the graph
        else:
            _, graph_tok = measure(lambda: run_graph(q))

        final = "graph" if "graph" in used else "classic"
        rows.append({
            "question": q, "expected": expected, "routed": used, "reason": r["reason"],
            "route_ok": (final == expected) if expected else None,
            "router_tokens": router_tok, "always_classic": classic_tok, "always_graph": graph_tok,
        })
        time.sleep(args.pause)

    # ---------- report ----------
    print(f"\n{'#':>2}  {'expected':8} {'routed':15} {'ok':3} {'router':>8} {'classic':>8} {'graph':>8}")
    for i, row in enumerate(rows, 1):
        ok = {True: "✓", False: "✗", None: "-"}[row["route_ok"]]
        print(f"{i:>2}  {str(row['expected']):8} {row['routed']:15} {ok:3} "
              f"{row['router_tokens']:>8} {row['always_classic']:>8} {row['always_graph']:>8}")

    tot_router = sum(r["router_tokens"] for r in rows)
    tot_classic = sum(r["always_classic"] for r in rows)
    tot_graph = sum(r["always_graph"] for r in rows)
    judged = [r for r in rows if r["route_ok"] is not None]
    acc = sum(r["route_ok"] for r in judged) / len(judged) * 100 if judged else 0

    print(f"\nTOTAL tokens  router: {tot_router:,} | always-classic: {tot_classic:,} | "
          f"always-graph: {tot_graph:,}")
    if tot_graph:
        print(f"Router saves {100 * (1 - tot_router / tot_graph):.1f}% vs always using the graph agent")
    print(f"Routing accuracy: {acc:.0f}% ({sum(r['route_ok'] for r in judged)}/{len(judged)})")
    if args.assume_graph:
        print(f"(always-graph uses an assumed {args.assume_graph:,} tokens per question)")

    json.dump(rows, open("compare_results.json", "w"), indent=2)
    print("Saved compare_results.json")


if __name__ == "__main__":
    main()
