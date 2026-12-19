"""Paired significance tests on the 10 judged product queries (Q1-Q10).

Reads per-query trec_eval_win output (made from judging/, grades in ESCI order
GRADES = {"E": 0, "S": 1, "C": 2, "I": 3}, flipped to relevance inside trec_eval_win.py):
    testing/results/judge_q_{bm25,rm3,qld}.txt   lines: measure  qid  score  ("all" lines skipped)
Compares BM25 vs BM25+RM3 and BM25 vs QLD on nDCG@10 and MAP with a two-sided paired t-test,
a Wilcoxon signed-rank test, a paired bootstrap 95% CI on the mean difference (10,000 resamples,
seed 0) and improved/hurt/tied counts. Writes testing/results/judge_significance.csv and prints
markdown tables.

Run from the repo root:
    C:\\Users\\eekan\\anaconda3\\envs\\ir\\python.exe testing/judge_significance.py
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RESULTS = Path(__file__).resolve().parent / "results"
RUNS = {"BM25": "bm25", "BM25+RM3": "rm3", "QLD": "qld"}
MEASURES = {"ndcg_cut_10": "nDCG@10", "map": "MAP"}
QIDS = [f"Q{i}" for i in range(1, 11)]
BASELINE = "BM25"
SYSTEMS = ["BM25+RM3", "QLD"]
N_BOOT, SEED = 10_000, 0


def read_per_query(path):
    scores = {m: {} for m in MEASURES}
    all_lines = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            measure, qid, score = line.split()
            if qid == "all":
                all_lines[measure] = float(score)
            elif measure in scores:
                scores[measure][qid] = float(score)
    for m in MEASURES:
        if sorted(scores[m], key=lambda q: (len(q), q)) != QIDS:
            raise ValueError(f"{path}: {m} has queries {sorted(scores[m])}, expected Q1-Q10")
        mean = np.mean([scores[m][q] for q in QIDS])
        if m in all_lines and abs(mean - all_lines[m]) > 1e-4 + 1e-9:
            raise ValueError(f"{path}: {m} per-query mean {mean:.4f} != all line {all_lines[m]:.4f}")
    return {m: np.array([scores[m][q] for q in QIDS]) for m in MEASURES}


def compare(base, other, rng):
    d = other - base
    t = stats.ttest_rel(other, base)
    if np.all(d == 0):
        w_stat, w_p = math.nan, math.nan
    else:
        w = stats.wilcoxon(other, base)
        w_stat, w_p = float(w.statistic), float(w.pvalue)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "mean_diff": d.mean(), "ci_low": lo, "ci_high": hi,
        "t_stat": float(t.statistic), "t_p": float(t.pvalue),
        "wilcoxon_stat": w_stat, "wilcoxon_p": w_p,
        "improved": int((d > 0).sum()), "hurt": int((d < 0).sum()), "tied": int((d == 0).sum()),
    }


def fmt_p(p):
    return "NaN" if math.isnan(p) else f"{p:.4f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # so "—" survives the Windows console
    data = {name: read_per_query(RESULTS / f"judge_q_{tag}.txt") for name, tag in RUNS.items()}

    rows = []
    for m, label in MEASURES.items():
        for sys_name in SYSTEMS:
            # Fresh seed-0 generator per comparison, so each CI is reproducible on its own.
            res = compare(data[BASELINE][m], data[sys_name][m], np.random.default_rng(SEED))
            rows.append({"measure": label, "baseline": BASELINE, "system": sys_name, "n": len(QIDS),
                         "mean_baseline": data[BASELINE][m].mean(), "mean_system": data[sys_name][m].mean(),
                         **res})

    out = RESULTS / "judge_significance.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    names = list(RUNS)
    for m, label in MEASURES.items():
        print(f"**Per-query {label}**\n")
        print("| Query | " + " | ".join(names) + " |")
        print("|---|" + "---:|" * len(names))
        for i, q in enumerate(QIDS):
            print(f"| {q} | " + " | ".join(f"{data[n][m][i]:.4f}" for n in names) + " |")
        print("| **Mean** | " + " | ".join(f"**{data[n][m].mean():.4f}**" for n in names) + " |\n")

    by = {(r["measure"], r["system"]): r for r in rows}
    print("**Results**\n")
    print("| Model | nDCG@10 | MAP | t-test p vs BM25 (nDCG@10) | t-test p vs BM25 (MAP) |")
    print("|---|---:|---:|---:|---:|")
    for n in names:
        ps = ["—", "—"] if n == BASELINE else [fmt_p(by[(lab, n)]["t_p"]) for lab in MEASURES.values()]
        print(f"| {n} | {data[n]['ndcg_cut_10'].mean():.4f} | {data[n]['map'].mean():.4f} | {ps[0]} | {ps[1]} |")
    print()
    for r in rows:
        print(f"- {r['system']} vs {r['baseline']}, {r['measure']}: mean diff {r['mean_diff']:+.4f}, "
              f"95% CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}], Wilcoxon p = {fmt_p(r['wilcoxon_p'])}, "
              f"improved/hurt/tied = {r['improved']}/{r['hurt']}/{r['tied']}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
