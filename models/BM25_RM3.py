# BM25 + RM3 on Amazon ESCI (US products), evaluated with nDCG@10, Recall@100, judged@10.
# Index, queries, metrics and the BM25 model all come from bm25.py, so both models are run the same way.
# Parameters are tuned on the TRAIN split; the TEST split is used once, with the best settings.
# Run:  C:\Users\eekan\anaconda3\envs\ir\python.exe models/BM25_RM3.py
import os                                             # NEW: to build the CSV output paths
from itertools import product                         # NEW: loops over every combination in a grid
import pandas as pd                                   # NEW: to save the tuning results as CSV tables
from pyserini.analysis import Analyzer, get_lucene_analyzer  # NEW: stems query words the same way the index does
from bm25 import (BM25Model, ensure_index, load_queries_and_qrels, evaluate, show_example, RUNS_DIR,
                  per_query, judged_at_k,         # NEW: per_query and judged_at_k, for the helped/hurt analysis
                  paired_test, ndcg_at_k, recall_at_k)  # NEW: for the paired significance test

NUM_TEST_QUERIES = 1000   # sample size to keep runs fast; 0 = all test queries
NUM_TRAIN_QUERIES = 2000  # NEW: training queries used for tuning; 0 = all train queries (slow)
SEED = 42

# NEW: the parameter grids searched on the training split
K1_GRID = [0.3, 0.6, 0.9, 1.2, 1.5, 2.0]            # BM25 term-frequency saturation
B_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]             # BM25 document-length normalization
FB_DOCS_GRID = [3, 5, 10, 20]                       # RM3: number of feedback documents
FB_TERMS_GRID = [5, 10, 20, 30]                     # RM3: number of expansion terms
QUERY_WEIGHT_GRID = [0.3, 0.5, 0.7, 0.9]            # RM3: weight kept on the original query


def report(label, m):
    """NEW: print one line of metrics (same format as before, reused for both models)."""
    print(f'{label:<10}nDCG@10={m["nDCG@10"]:.4f}  Recall@100={m["Recall@100"]:.4f}  '
          f'judged@10={m["judged@10"]:.4f}  unlabeled@10={1 - m["judged@10"]:.1%} '
          f'(~{10 * (1 - m["judged@10"]):.1f} of 10 per query)')


def tune_bm25(model, queries, qrels):
    """NEW: try every (k1, b) on the training queries; return a table sorted best-first by nDCG@10."""
    rows = []
    for k1, b in product(K1_GRID, B_GRID):
        model.searcher.set_bm25(k1=k1, b=b)                       # change BM25 settings without reopening the index
        rows.append({"k1": k1, "b": b, **evaluate(model.run(queries), qrels)})
        print(f'  k1={k1:<4} b={b:<4} nDCG@10={rows[-1]["nDCG@10"]:.4f}')
    return pd.DataFrame(rows).sort_values("nDCG@10", ascending=False)


def tune_rm3(model, queries, qrels):
    """NEW: with BM25 fixed, try every RM3 setting on the training queries; sorted best-first by nDCG@10."""
    rows = []
    for docs, terms, w in product(FB_DOCS_GRID, FB_TERMS_GRID, QUERY_WEIGHT_GRID):
        model.use_rm3(fb_terms=terms, fb_docs=docs, original_query_weight=w)
        rows.append({"fb_docs": docs, "fb_terms": terms, "query_weight": w, **evaluate(model.run(queries), qrels)})
        print(f'  fb_docs={docs:<3} fb_terms={terms:<3} weight={w:<4} nDCG@10={rows[-1]["nDCG@10"]:.4f}')
    model.searcher.unset_rm3()                                    # leave the model as plain BM25 afterwards
    return pd.DataFrame(rows).sort_values("nDCG@10", ascending=False)


def rm3_analysis(model, bm25_run, rm3_run, queries, qrels, n=10, n_terms=8):
    """NEW: queries where RM3 helped / hurt nDCG@10 most, with the expansion terms RM3 added.
    RM3 must be switched on in `model` (it computes the feedback terms).
    Saves every query to runs/rm3_per_query.csv and prints the top and bottom n."""
    bm25_nd, rm3_nd = per_query(bm25_run, qrels), per_query(rm3_run, qrels)
    stem = Analyzer(get_lucene_analyzer())                      # same Porter-stemming analyzer as the default index

    rows = []
    for q in bm25_nd.keys() & rm3_nd.keys():
        terms = model.searcher.get_feedback_terms(queries[q]) or {}   # expanded query: term -> weight
        original = set(stem.analyze(queries[q]))                      # the query's own (stemmed) words
        added = [t for t, _ in sorted(terms.items(), key=lambda x: -x[1]) if t not in original]
        rows.append({
            "qid": q, "query": queries[q], "words": len(queries[q].split()),
            "nDCG_bm25": bm25_nd[q], "nDCG_rm3": rm3_nd[q], "diff": rm3_nd[q] - bm25_nd[q],
            "judged_bm25": judged_at_k(bm25_run[q], qrels[q]),        # labeled share of top 10: a "hurt" query with
            "judged_rm3": judged_at_k(rm3_run[q], qrels[q]),          # low judged_rm3 may just be missing labels
            "added_terms": " ".join(added[:n_terms]),
        })
    df = pd.DataFrame(rows).sort_values("diff", ascending=False)
    df.to_csv(os.path.join(RUNS_DIR, 'rm3_per_query.csv'), index=False)

    print(f'\nRM3 vs BM25 per query (nDCG@10): helped {(df["diff"] > 0).sum()}, '
          f'hurt {(df["diff"] < 0).sum()}, unchanged {(df["diff"] == 0).sum()}')
    cols = ["query", "nDCG_bm25", "nDCG_rm3", "diff", "judged_bm25", "judged_rm3", "added_terms"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 60, "display.float_format", "{:.3f}".format):
        print(f'\nRM3 HELPED most ({n} queries):')
        print(df.head(n)[cols].to_string(index=False))
        print(f'\nRM3 HURT most ({n} queries):')
        print(df.tail(n).iloc[::-1][cols].to_string(index=False))
    return df


def significance(bm25_run, rm3_run, qrels, alpha=0.05):
    """NEW: paired significance tests of BM25+RM3 against BM25 on the same test queries."""
    print(f'\nPaired significance test, BM25+RM3 vs BM25 (same test queries, alpha={alpha}):')
    for name, fn in [("nDCG@10", ndcg_at_k), ("Recall@100", recall_at_k)]:
        t = paired_test(bm25_run, rm3_run, qrels, fn)
        verdict = "significant" if max(t["p_ttest"], t["p_random"]) < alpha else "NOT significant"
        print(f'  {name:<11} BM25={t["mean_a"]:.4f}  RM3={t["mean_b"]:.4f}  diff={t["diff"]:+.4f}  '
              f'p(t-test)={t["p_ttest"]:.4f}  p(randomization)={t["p_random"]:.4f}  -> {verdict}  '
              f'[RM3 better on {t["b_better"]}, worse on {t["a_better"]}, tied on {t["ties"]} of {t["n"]} queries]')


if __name__ == '__main__':
    index_dir = ensure_index()
    # NEW: two disjoint query sets: train for tuning, test for the final numbers
    train_q, train_qrels = load_queries_and_qrels(num_queries=NUM_TRAIN_QUERIES, seed=SEED, split="train")
    test_q, test_qrels = load_queries_and_qrels(num_queries=NUM_TEST_QUERIES, seed=SEED, split="test")

    model = BM25Model(index_dir)
    print(f'{model.searcher.num_docs:,} documents indexed, {len(train_q)} train / {len(test_q)} test queries')
    os.makedirs(RUNS_DIR, exist_ok=True)

    # NEW: step 1, tune BM25 (k1, b) on train
    print('\nTuning BM25 on train...')
    bm25_grid = tune_bm25(model, train_q, train_qrels)
    bm25_grid.to_csv(os.path.join(RUNS_DIR, 'tune_bm25.csv'), index=False)   # full grid, for a heatmap/table
    k1, b = bm25_grid.iloc[0][["k1", "b"]]
    print(f'Best BM25 on train: k1={k1}, b={b}  nDCG@10={bm25_grid.iloc[0]["nDCG@10"]:.4f}')
    model.searcher.set_bm25(k1=k1, b=b)                                      # keep the best BM25 for RM3 tuning

    # NEW: step 2, tune RM3 on train, with BM25 fixed at the best k1, b
    print('\nTuning RM3 on train...')
    rm3_grid = tune_rm3(model, train_q, train_qrels)
    rm3_grid.to_csv(os.path.join(RUNS_DIR, 'tune_rm3.csv'), index=False)
    best = rm3_grid.iloc[0]
    fb_docs, fb_terms, weight = int(best["fb_docs"]), int(best["fb_terms"]), float(best["query_weight"])
    print(f'Best RM3 on train: fb_docs={fb_docs}, fb_terms={fb_terms}, weight={weight}  nDCG@10={best["nDCG@10"]:.4f}')

    # NEW: step 3, evaluate once on test with the tuned settings (BM25 alone, then BM25 + RM3)
    print(f'\nTest results (k1={k1}, b={b}):')
    bm25_run = model.run(test_q, name='bm25_tuned')                          # RM3 is off here (unset in tune_rm3)
    report('BM25', evaluate(bm25_run, test_qrels))

    model.use_rm3(fb_terms=fb_terms, fb_docs=fb_docs, original_query_weight=weight)
    run = model.run(test_q, name='bm25_rm3_tuned')                           # changed: was 'bm25_rm3' with defaults
    report('BM25+RM3', evaluate(run, test_qrels))                            # changed: label was 'BM25'
    show_example(model, run, test_q, test_qrels)

    # NEW: step 4, is the RM3 vs BM25 difference statistically significant?
    significance(bm25_run, run, test_qrels)

    # NEW: step 5, where RM3 helped and hurt most on test, and which terms it added (RM3 is still on here)
    rm3_analysis(model, bm25_run, run, test_q, test_qrels)
