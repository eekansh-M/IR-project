"""Windows stand-in for `python -m pyserini.eval.trec_eval` (Pyserini ships no 64-bit Windows trec_eval).

Same flags and output layout as trec_eval, for the measures we use:
    python trec_eval_win.py -c -l 2 -m ndcg_cut.10 -m map qrels.txt ../runs/judge_run_bm25.txt
    add -q for per-query scores

Grades in qrels.txt are in ESCI order, as in bm25.py: E=0 (exact) S=1 C=2 I=3 (irrelevant).
They are flipped on read to relevance = 3 - grade (E=3, S=2, C=1, I=0), so:
  - nDCG gain: E=3, S=2, C=1, I=0
  - -l 2 counts E and S as relevant for MAP (relevance >= 2, i.e. grade <= 1)

Follows trec_eval 9.x rules:
  - the run is re-sorted by score (desc), ties broken by docid (desc); the rank column is ignored
  - ndcg_cut.k: gain = judged grade (linear), discount log2(rank+1), ideal ranking from all judged
    grades of the query; -l does NOT affect nDCG (same as trec_eval)
  - map: a doc is relevant if grade >= -l (default 1); AP divides by the number of relevant docs in
    the qrels, and is 0 for a query with none
  - unjudged retrieved docs count as grade 0
  - without -c: average over queries in both qrels and run; with -c: over every qrels query,
    a query missing from the run scores 0
Standard library only.
"""
import argparse, math
from collections import defaultdict


# Our qrels use the ESCI grade order from bm25.py: lower = more relevant.
GRADES = {"E": 0, "S": 1, "C": 2, "I": 3}
IRRELEVANT = GRADES["I"]  # 3


def read_qrels(path):
    """Read ESCI-order grades (E=0 best ... I=3 irrelevant) and flip them to trec_eval's
    higher-is-better relevance (E=3, S=2, C=1, I=0), so all scoring below works as in trec_eval."""
    qrels = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q, _, d, g = line.split()[:4]
                qrels[q][d] = IRRELEVANT - int(g)
    return qrels


def read_run(path):
    run = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q, _, d, _, s = line.split()[:5]
                run[q].append((float(s), d))
    return {q: [d for _, d in sorted(docs, reverse=True)] for q, docs in run.items()}


def ndcg_cut(ranked, judged, k):
    dcg = sum(judged.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if judged.get(d, 0) > 0)
    ideal = sorted((g for g in judged.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(ranked, judged, rel_level):
    num_rel = sum(g >= rel_level for g in judged.values())
    if num_rel == 0:
        return 0.0
    hits, total = 0, 0.0
    for i, d in enumerate(ranked):
        if judged.get(d, 0) >= rel_level:
            hits += 1
            total += hits / (i + 1)
    return total / num_rel


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", action="store_true", help="average over all queries in the qrels")
    p.add_argument("-q", action="store_true", help="also print per-query scores")
    p.add_argument("-l", type=int, default=1,
                   help="minimum flipped relevance counted as relevant (default 1 = E/S/C; 2 = E/S; 3 = E only)")
    p.add_argument("-m", action="append", default=[], help="measure: map or ndcg_cut.K (repeatable)")
    p.add_argument("qrels")
    p.add_argument("run")
    a = p.parse_args()

    measures = a.m or ["map", "ndcg_cut.10"]
    funcs = {}
    for m in measures:
        if m == "map":
            funcs["map"] = lambda r, j: average_precision(r, j, a.l)
        elif m.startswith("ndcg_cut."):
            for k in m.split(".", 1)[1].split(","):
                funcs[f"ndcg_cut_{k}"] = (lambda kk: lambda r, j: ndcg_cut(r, j, kk))(int(k))
        else:
            p.error(f"unsupported measure: {m} (supported: map, ndcg_cut.K)")

    qrels, run = read_qrels(a.qrels), read_run(a.run)
    qids = sorted(qrels) if a.c else sorted(set(qrels) & set(run))
    qids.sort(key=lambda q: (len(q), q))  # Q1, Q2, ..., Q10

    for name, fn in funcs.items():
        scores = [fn(run.get(q, []), qrels[q]) for q in qids]
        if a.q:
            for q, s in zip(qids, scores):
                print(f"{name:<22}\t{q}\t{s:.4f}")
        print(f"{name:<22}\tall\t{(sum(scores) / len(scores) if scores else 0.0):.4f}")


if __name__ == "__main__":
    main()
