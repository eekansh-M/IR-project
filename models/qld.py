# Query likelihood with Dirichlet smoothing (QLD), with and without RM3.
# The same index, queries, metrics and protocol are used as in BM25_RM3.py:
# parameters are tuned on the TRAIN split and the TEST split is used once with the best settings.
#
# Run from the project root:   python models/qld.py
# Writes (runs/):  qld.txt, qld_rm3.txt            (default settings: mu=1000; RM3 10 docs / 10 terms / 0.5)
#                  qld_tuned.txt, qld_rm3_tuned.txt (tuned on train)
#                  tune_qld.csv, tune_qld_rm3.csv   (full tuning grids)
import os
from itertools import product
import pandas as pd
from bm25 import (BM25Model, ensure_index, load_queries_and_qrels, evaluate, show_example, RUNS_DIR)

# Same test sample as BM25 scripts so runs pair up in significance tests
NUM_TEST_QUERIES = 1000 
NUM_TRAIN_QUERIES = 2000
SEED = 42

DEFAULT_MU = 1000
MU_GRID = [50, 100, 200, 500, 1000, 1500, 2000, 3000, 5000]
# RM3 grids are the same as for BM25+RM3, so the two models are tuned equally
FB_DOCS_GRID = [3, 5, 10, 20]
FB_TERMS_GRID = [5, 10, 20, 30]
QUERY_WEIGHT_GRID = [0.3, 0.5, 0.7, 0.9]


class QLDModel(BM25Model):
    """Query likelihood with Dirichlet smoothing over the same ESCI index."""

    def __init__(self, *args, mu=DEFAULT_MU, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_mu(mu)

    def set_mu(self, mu):
        self.searcher.set_qld(mu=mu)
        return self


def report(label, m):
    print(f'{label:<10}nDCG@10={m["nDCG@10"]:.4f}  Recall@100={m["Recall@100"]:.4f}  '
          f'judged@10={m["judged@10"]:.4f}  unlabeled@10={1 - m["judged@10"]:.1%}')


def tune_mu(model, queries, qrels):
    """Tunes mu value on the training queries and return a table sorted best-first by nDCG@10."""
    rows = []
    for mu in MU_GRID:
        model.set_mu(mu)
        rows.append({"mu": mu, **evaluate(model.run(queries), qrels)})
        print(f'  mu={mu:<5} nDCG@10={rows[-1]["nDCG@10"]:.4f}')
    return pd.DataFrame(rows).sort_values("nDCG@10", ascending=False)


def tune_rm3(model, queries, qrels):
    """Tunes RM3 on the training queries With mu fixed, sorted best-first by nDCG@10."""
    rows = []
    for docs, terms, w in product(FB_DOCS_GRID, FB_TERMS_GRID, QUERY_WEIGHT_GRID):
        model.use_rm3(fb_terms=terms, fb_docs=docs, original_query_weight=w)
        rows.append({"fb_docs": docs, "fb_terms": terms, "query_weight": w, **evaluate(model.run(queries), qrels)})
        print(f'  fb_docs={docs:<3} fb_terms={terms:<3} weight={w:<4} nDCG@10={rows[-1]["nDCG@10"]:.4f}')
    model.searcher.unset_rm3()
    return pd.DataFrame(rows).sort_values("nDCG@10", ascending=False)


if __name__ == '__main__':
    index_dir = ensure_index()
    train_q, train_qrels = load_queries_and_qrels(num_queries=NUM_TRAIN_QUERIES, seed=SEED, split="train")
    test_q, test_qrels = load_queries_and_qrels(num_queries=NUM_TEST_QUERIES, seed=SEED, split="test")
    os.makedirs(RUNS_DIR, exist_ok=True)

    model = QLDModel(index_dir)
    print(f'{model.searcher.num_docs:,} documents indexed, {len(train_q)} train / {len(test_q)} test queries')

    # Default settings on test (the untuned comparison, like bm25 / bm25_rm3)
    print(f'\nDefault settings on test (mu={DEFAULT_MU}):')
    report('QLD', evaluate(model.run(test_q, name='qld'), test_qrels))
    model.use_rm3()
    report('QLD+RM3', evaluate(model.run(test_q, name='qld_rm3'), test_qrels))
    model.searcher.unset_rm3()

    # Tune mu on train
    print('\nTuning QLD mu on train...')
    mu_grid = tune_mu(model, train_q, train_qrels)
    mu_grid.to_csv(os.path.join(RUNS_DIR, 'tune_qld.csv'), index=False)
    mu = int(mu_grid.iloc[0]["mu"])
    print(f'Best mu on train: {mu}  nDCG@10={mu_grid.iloc[0]["nDCG@10"]:.4f}')
    model.set_mu(mu)

    # Tune RM3 on train with mu fixed
    print('\nTuning RM3 (on top of QLD) on train...')
    rm3_grid = tune_rm3(model, train_q, train_qrels)
    rm3_grid.to_csv(os.path.join(RUNS_DIR, 'tune_qld_rm3.csv'), index=False)
    best = rm3_grid.iloc[0]
    fb_docs, fb_terms, weight = int(best["fb_docs"]), int(best["fb_terms"]), float(best["query_weight"])
    print(f'Best RM3 on train: fb_docs={fb_docs}, fb_terms={fb_terms}, weight={weight}  nDCG@10={best["nDCG@10"]:.4f}')

    # Evaluate tuned settings once on test
    print(f'\nTuned test results (mu={mu}):')
    report('QLD', evaluate(model.run(test_q, name='qld_tuned'), test_qrels))
    model.use_rm3(fb_terms=fb_terms, fb_docs=fb_docs, original_query_weight=weight)
    run = model.run(test_q, name='qld_rm3_tuned')
    report('QLD+RM3', evaluate(run, test_qrels))
    show_example(model, run, test_q, test_qrels)
