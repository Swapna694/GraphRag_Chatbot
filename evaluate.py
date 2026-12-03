"""Evaluate the GraphRAG chatbot with two metrics: Recall@k and latency.

Usage:
    python evaluate.py            # k = 3
    python evaluate.py --k 5      # Recall@5 instead

Recall@k   average share of the required evidence terms (see eval_set.json) found in
           the retrieved context. Reported for vector search only (top-k chunks) and
           for GraphRAG (chunks + graph facts), so you can see what the graph adds.
Latency    retrieval time per question: average and p95, in seconds.

No Gemini calls are made, so this runs in seconds and uses no free-tier quota.
"""
import argparse
import json
import re
import statistics
import numpy as np
from rag import retrieve


def norm(s):
    return re.sub(r"\s+", " ", s.lower())


def found(terms, text):
    text = norm(text)
    return [t for t in terms if norm(t) in text]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="eval_set.json")
    ap.add_argument("--k", type=int, default=3, help="chunks to retrieve (the k in Recall@k)")
    args = ap.parse_args()
    k = args.k

    with open(args.file, encoding="utf-8") as f:
        data = json.load(f)

    retrieve("warm up", k, 15)       # load models and open connections before timing

    rows = []
    for i, item in enumerate(data, 1):
        q, ev = item["question"], item["evidence"]

        tm = {}
        chunks, facts, _ = retrieve(q, k, 15, tm)
        latency = tm["embed"] + tm["vector_search"] + tm["graph"]

        # Vector only: just the top-k chunks found by similarity search
        vec_text = " ".join(c["text"] for c in chunks if c["score"] is not None)
        vec_recall = len(found(ev, vec_text)) / len(ev)

        # GraphRAG: all chunks plus the graph facts (what Gemini actually receives)
        ctx = " ".join(c["text"] for c in chunks) + " " + " ".join(
            f"{s} {t.replace('_', ' ')} {o}" for s, t, o in facts)
        hit = found(ev, ctx)
        graph_recall = len(hit) / len(ev)
        missing = [t for t in ev if t not in hit]

        rows.append({"question": q, "vector_recall": vec_recall,
                     "graph_recall": graph_recall, "retrieval_s": latency,
                     "missing": missing})
        line = (f"{i:>2}. vector {vec_recall:.2f} | graph {graph_recall:.2f} "
                f"| {latency:.2f}s | {q[:50]}")
        if missing:
            line += f"  (missing: {', '.join(missing)})"
        print(line)

    lats = [r["retrieval_s"] for r in rows]
    print("\n" + "=" * 60)
    print(f"Questions: {len(rows)}   k = {k}")
    print(f"Recall@{k}   vector only {statistics.mean(r['vector_recall'] for r in rows):.2f}"
          f"   ->   GraphRAG {statistics.mean(r['graph_recall'] for r in rows):.2f}")
    print(f"Latency     avg {statistics.mean(lats):.2f}s   p95 {float(np.percentile(lats, 95)):.2f}s")
    print("=" * 60)

    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print("Per-question details saved to eval_results.json")


if __name__ == "__main__":
    main()
