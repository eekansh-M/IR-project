"""
Paired significance tests between the BM25 / BM25+RM3 runs (nDCG@10 and Recall@100).

How to run (from the project root, IR-project/):
  python testing/significance.py                      # all default comparisons (below)
  python testing/significance.py --pairs bm25:bm25_tuned bm25_tuned:bm25_rm3_tuned   # custom a:b pairs

Reads TREC run files runs/<name>.txt (written by the model scripts / tuning). Each pair "a:b" tests
whether b differs from a. Default pairs:
  bm25:bm25_tuned            tuning BM25
  bm25_rm3:bm25_rm3_tuned    tuning BM25+RM3
  bm25:bm25_rm3              RM3 on untuned BM25
  bm25_tuned:bm25_rm3_tuned  RM3 on tuned BM25
  bm25:bm25_rm3_tuned        baseline vs. best model
  qld:..., bm25:qld, ...     query likelihood (run models/qld.py first; pairs with a missing run file are skipped)
Runs must cover the same queries (same --num_queries / --seed); only common queries are compared.
The dataset folder is found automatically (data/ or esci-data/shopping_queries_dataset/);
set the ESCI_DATA_DIR environment variable to override.

Outputs: testing/results/perquery_<run>.csv and testing/results/significance_<b>_vs_<a>.csv
"""
import argparse, os
import numpy as np
import pandas as pd
from scipy import stats

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"))
from bm25 import (load_queries_and_qrels, ndcg_at_k, recall_at_k, judged_at_k,
                  DATA_DIR, RUNS_DIR)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

METRICS = {"ndcg_10": lambda r, q: ndcg_at_k(r, q, 10),
           "recall_100": lambda r, q: recall_at_k(r, q, 100),
           "judged_10": lambda r, q: judged_at_k(r, q, 10)}


def read_run(path):
    """TREC run file -> {qid: [product_id, ...]} best first."""
    run = {}
    with open(path) as f:
        for line in f:
            q, _, d, rank, *_ = line.split()
            run.setdefault(q, []).append((int(rank), d))
    return {q: [d for _, d in sorted(v)] for q, v in run.items()}


def perquery(run, qrels):
    """Per-query metric table; undefined metrics (no relevant docs) become NaN."""
    rows = {q: {m: fn(ranked, qrels[q]) for m, fn in METRICS.items()} for q, ranked in run.items()}
    return pd.DataFrame.from_dict(rows, orient="index", dtype=float)


DEFAULT_PAIRS = ["bm25:bm25_tuned", "bm25_rm3:bm25_rm3_tuned", "bm25:bm25_rm3",
                 "bm25_tuned:bm25_rm3_tuned", "bm25:bm25_rm3_tuned",
                 # query likelihood (models/qld.py): tuning, RM3 effect, and QLD vs BM25
                 "qld:qld_tuned", "qld_rm3:qld_rm3_tuned", "qld:qld_rm3", "qld_tuned:qld_rm3_tuned",
                 "bm25:qld", "bm25_tuned:qld_tuned", "bm25_rm3_tuned:qld_rm3_tuned"]


def load_perquery(name, runs_dir, out_dir, qrels, cache={}):
    if name not in cache:
        path = os.path.join(runs_dir, f"{name}.txt")
        if not os.path.exists(path):
            raise SystemExit(f"Missing run file: {path}")
        cache[name] = perquery(read_run(path), qrels)
        cache[name].to_csv(os.path.join(out_dir, f"perquery_{name}.csv"))
    return cache[name]


def paired_tests(runs_dir, out_dir, qrels, a="bm25", b="bm25_rm3", metrics=("ndcg_10", "recall_100"),
                 n_boot=10000, seed=0):
    pa = load_perquery(a, runs_dir, out_dir, qrels)
    pb = load_perquery(b, runs_dir, out_dir, qrels)
    # pair on identical queries only
    common = pa.index.intersection(pb.index)
    pa, pb = pa.loc[common], pb.loc[common]
    print(f"\n=== paired tests: {b} vs {a} on {len(common)} common queries ===")

    rng = np.random.default_rng(seed)
    rows = []
    for m in metrics:
        ok = pa[m].notna() & pb[m].notna()
        x, y = pa[m][ok].to_numpy(), pb[m][ok].to_numpy()
        d = y - x
        t_stat, t_p = stats.ttest_rel(y, x)
        try:
            # fails if all differences are 0
            w_stat, w_p = stats.wilcoxon(y, x)
        except ValueError:
            w_stat, w_p = np.nan, np.nan
        # paired bootstrap 95% CI on the mean difference
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        boots = d[idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({
            "metric": m, "n_queries": len(d),
            f"mean_{a}": x.mean(), f"mean_{b}": y.mean(),
            "mean_diff": d.mean(), "ci95_low": lo, "ci95_high": hi,
            "queries_improved": int((d > 0).sum()), "queries_hurt": int((d < 0).sum()),
            "queries_tied": int((d == 0).sum()),
            "ttest_p": t_p, "wilcoxon_p": w_p,
            "sig_at_0.05_ttest": t_p < 0.05,
            "sig_bonferroni_ttest": t_p < 0.05 / len(metrics),
        })
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, f"significance_{b}_vs_{a}.csv"), index=False)
    print(res.round(4).T.to_string(header=False))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default=RUNS_DIR)
    ap.add_argument("--out_dir", default=RESULTS_DIR)
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--pairs", nargs="+", default=DEFAULT_PAIRS, help="a:b pairs; tests whether b differs from a")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    _, qrels = load_queries_and_qrels(a.data_dir, num_queries=0)
    for pair in a.pairs:
        x, y = pair.split(":")
        if not all(os.path.exists(os.path.join(a.runs_dir, f"{r}.txt")) for r in (x, y)):
            print(f"\nskipping {pair}: run file missing")
            continue
        paired_tests(a.runs_dir, a.out_dir, qrels, x, y)
