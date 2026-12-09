"""
Paired significance tests for BM25 vs BM25+RM3 (nDCG@10 and Recall@100).

How to run (from the project root, IR-project/):
  1. python models/bm25.py (writes to runs/bm25.txt)
  2. python models/BM25_RM3.py (writes runs/bm25_rm3.txt)
  3. python testing/significance.py

Both models must use the same --num_queries / --seed (defaults: 1000 / 42) so the queries pair up.
The dataset folder is found automatically (data/ or esci-data/shopping_queries_dataset/);
set the ESCI_DATA_DIR environment variable to override.

Outputs: esci_us/perquery_bm25.csv, esci_us/perquery_bm25_rm3.csv, esci_us/significance.csv
"""
import argparse, os
import numpy as np
import pandas as pd
from scipy import stats

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"))
from bm25 import (load_queries_and_qrels, ndcg_at_k, recall_at_k, judged_at_k,
                  DATA_DIR, RUNS_DIR, OUT_DIR)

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


def paired_tests(runs_dir, out_dir, data_dir, a="bm25", b="bm25_rm3", metrics=("ndcg_10", "recall_100"),
                 n_boot=10000, seed=0):
    _, qrels = load_queries_and_qrels(data_dir, num_queries=0)
    pa = perquery(read_run(os.path.join(runs_dir, f"{a}.txt")), qrels)
    pb = perquery(read_run(os.path.join(runs_dir, f"{b}.txt")), qrels)
    pa.to_csv(os.path.join(out_dir, f"perquery_{a}.csv"))
    pb.to_csv(os.path.join(out_dir, f"perquery_{b}.csv"))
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
    res.to_csv(os.path.join(out_dir, "significance.csv"), index=False)
    print(res.round(4).T.to_string(header=False))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default=RUNS_DIR)
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--data_dir", default=DATA_DIR)
    a = ap.parse_args()
    paired_tests(a.runs_dir, a.out_dir, a.data_dir)
