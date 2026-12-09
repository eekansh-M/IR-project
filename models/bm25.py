import argparse, json, math, os, random
import pandas as pd
from pyserini.search.lucene import LuceneSearcher

from esci_index import build_corpus, write_jsonl, run_index

GRADES = {"E": 0, "S": 1, "C": 2, "I": 3}

# Paths relative to this file, so the script works from any folder:
#   IR-project/
#     esci_us/            <- corpus + Lucene index (shared with BM25_RM3.py)
#     runs/               <- TREC run files
#     data/               <- shopping_queries_dataset_*.parquet
#     models/
#       bm25.py, esci_index.py
MODELS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(MODELS_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUT_DIR = os.path.join(PROJECT_DIR, "esci_us")
INDEX_DIR = os.path.join(OUT_DIR, "index")
RUNS_DIR = os.path.join(PROJECT_DIR, "runs")


# ---------- index (reuses esci_index.py) ----------

def ensure_index(data_dir=DATA_DIR, out_dir=OUT_DIR, threads=4):
    """Build the corpus and Lucene index only if they don't already exist. Returns the index path."""
    corpus_dir = os.path.join(out_dir, "corpus")
    index_dir = os.path.join(out_dir, "index")
    if not os.path.exists(index_dir):
        corpus_file = os.path.join(corpus_dir, "docs.jsonl")
        if not os.path.exists(corpus_file):
            df = build_corpus(data_dir, small_only=False)
            print(f"US products to index: {len(df):,}")
            write_jsonl(df, corpus_file)
        run_index(corpus_dir, index_dir, threads)
    return index_dir


# ---------- queries and relevance judgments ----------

def load_queries_and_qrels(data_dir=DATA_DIR, num_queries=1000, seed=42, split="test"):  # split: "train" (for tuning) or "test" (for final results)
    """US queries from the small version of the given split; qrels[qid][product_id] = grade.
    num_queries=0 or None keeps all queries of that split."""
    ex = pd.read_parquet(
        os.path.join(data_dir, "shopping_queries_dataset_examples.parquet"),
        columns=["query_id", "query", "product_id", "esci_label", "product_locale", "split", "small_version"],
    )
    # keep only rows from the requested split (was hard-coded to "test"); ESCI fixes which queries are train vs test
    ex = ex[(ex.product_locale == "us") & (ex.split == split) & (ex.small_version == 1)]
    ex = ex.assign(qid=ex.query_id.astype(str), grade=ex.esci_label.map(GRADES))

    queries = dict(zip(ex.qid, ex["query"]))
    qrels = {q: dict(zip(g.product_id, g.grade)) for q, g in ex.groupby("qid")}

    if num_queries:
        random.seed(seed)
        queries = {q: queries[q] for q in random.sample(sorted(queries), num_queries)}
    return queries, qrels


# ---------- metrics ----------
# GRADES is rank-style: lower = more relevant (E=0 best, I=3 irrelevant).
# Unlabeled products count as irrelevant (grade I=3).
# judged@10 shows how often the top 10 contains such unlabeled products.

IRRELEVANT = GRADES["I"]  # 3


def gain(grade):
    """Turn a rank-style grade into an nDCG gain: E -> 7, S -> 3, C -> 1, I -> 0."""
    return 2 ** (IRRELEVANT - grade) - 1


def ndcg_at_k(ranked, rels, k=10):
    dcg = sum(gain(rels.get(d, IRRELEVANT)) / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1))
    ideal = sorted(rels.values())[:k]  # ascending: best grades (E=0) first
    idcg = sum(gain(g) / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else None


def recall_at_k(ranked, rels, k=100):
    relevant = {d for d, g in rels.items() if g < IRRELEVANT}  # E, S, C are relevant
    return sum(d in relevant for d in ranked[:k]) / len(relevant) if relevant else None


def judged_at_k(ranked, rels, k=10):
    return sum(d in rels for d in ranked[:k]) / k


def per_query(run, qrels, fn=ndcg_at_k):  # NEW: per-query scores, for significance tests and helped/hurt analysis
    """{qid: score} for one metric (default nDCG@10); queries where it is undefined are left out."""
    return {q: v for q, ranked in run.items() if (v := fn(ranked, qrels[q])) is not None}


def paired_test(run_a, run_b, qrels, fn=ndcg_at_k, trials=10000, seed=0):  # NEW: paired significance test
    """Compare two runs on the SAME queries, one metric at a time (default nDCG@10).
    Returns mean of each run, mean difference (b - a), and two p-values:
      - paired t-test (scipy.stats.ttest_rel)
      - randomization test: randomly swap a/b per query `trials` times and count how often the
        mean difference is at least as large as the real one (makes no normality assumption)."""
    import numpy as np
    from scipy.stats import ttest_rel
    a, b = per_query(run_a, qrels, fn), per_query(run_b, qrels, fn)
    qids = sorted(a.keys() & b.keys())                       # pair up the same queries in both runs
    x, y = np.array([a[q] for q in qids]), np.array([b[q] for q in qids])
    d = y - x                                                # per-query difference
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1, 1], size=(trials, len(d)))       # each row: a random swap of a/b per query
    p_rand = (np.abs((signs * d).mean(axis=1)) >= abs(d.mean())).mean()
    return {"n": len(qids), "mean_a": x.mean(), "mean_b": y.mean(), "diff": d.mean(),
            "p_ttest": ttest_rel(y, x).pvalue, "p_random": p_rand,
            "b_better": int((d > 0).sum()), "a_better": int((d < 0).sum()), "ties": int((d == 0).sum())}


def evaluate(run, qrels):
    """Mean of each metric over queries, skipping queries where it is undefined.
    run = {qid: [product_id, ...]} best-first, from any model."""
    metrics = {"nDCG@10": ndcg_at_k, "Recall@100": recall_at_k, "judged@10": judged_at_k}
    out = {}
    for name, fn in metrics.items():
        vals = [v for q, ranked in run.items() if (v := fn(ranked, qrels[q])) is not None]
        out[name] = sum(vals) / len(vals)
    return out


# ---------- model ----------

class BM25Model:
    """BM25 over the ESCI US index. Call use_rm3() to add RM3 query expansion on top."""

    def __init__(self, index_dir=INDEX_DIR, k1=0.9, b=0.4, threads=4):
        self.searcher = LuceneSearcher(index_dir)
        self.searcher.set_bm25(k1=k1, b=b)  # Pyserini defaults
        self.threads = threads

    def use_rm3(self, fb_terms=10, fb_docs=10, original_query_weight=0.5):
        """Turn on RM3 pseudo-relevance feedback. Returns self so calls can be chained."""
        self.searcher.set_rm3(fb_terms, fb_docs, original_query_weight)
        return self

    def search(self, query, k=10):
        """One query -> list of (product_id, score), best first."""
        return [(h.docid, h.score) for h in self.searcher.search(query, k=k)]

    def run(self, queries, k=100, name=None, runs_dir=RUNS_DIR):
        """{qid: query} -> {qid: [product_id, ...]} best first.
        If name is given, also saves the run in TREC format to runs_dir/name.txt."""
        qids = list(queries)
        results = self.searcher.batch_search([queries[q] for q in qids], qids, k=k, threads=self.threads)
        if name:
            os.makedirs(runs_dir, exist_ok=True)
            with open(os.path.join(runs_dir, f"{name}.txt"), "w") as f:
                for q in qids:
                    for rank, hit in enumerate(results[q], start=1):
                        f.write(f"{q} Q0 {hit.docid} {rank} {hit.score:.4f} {name}\n")
        return {q: [hit.docid for hit in results[q]] for q in qids}

    def evaluate(self, queries, qrels, k=100, name=None, runs_dir=RUNS_DIR):
        """Search all queries and return {'nDCG@10', 'Recall@100', 'judged@10'}."""
        return evaluate(self.run(queries, k=k, name=name, runs_dir=runs_dir), qrels)

    def text(self, product_id):
        """Stored product text for a product id."""
        return json.loads(self.searcher.doc(product_id).raw())["contents"]


def show_example(model, run, queries, qrels, n=5):
    """Sanity check: top n results for the first query."""
    qid = next(iter(queries))
    print(f'\nExample query: "{queries[qid]}"')
    for d in run[qid][:n]:
        print(f"  {d}  grade={qrels[qid].get(d, 'unlabeled')}  {model.text(d)[:80]}")


# ---------- main ----------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--runs_dir", default=RUNS_DIR)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--num_queries", type=int, default=1000, help="0 = all test queries")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k1", type=float, default=0.9)
    ap.add_argument("--b", type=float, default=0.4)
    a = ap.parse_args()

    index_dir = ensure_index(a.data_dir, a.out_dir, a.threads)
    queries, qrels = load_queries_and_qrels(a.data_dir, a.num_queries, a.seed)

    model = BM25Model(index_dir, k1=a.k1, b=a.b, threads=a.threads)
    print(f"{model.searcher.num_docs:,} documents indexed, {len(queries)} test queries")

    run = model.run(queries, name="bm25", runs_dir=a.runs_dir)
    m = evaluate(run, qrels)
    print(f'BM25      nDCG@10={m["nDCG@10"]:.4f}  Recall@100={m["Recall@100"]:.4f}  '
      f'judged@10 = {m["judged@10"]:.4f}  unlabeled@10 = {1 - m["judged@10"]:.1%} '
      f'(~{10 * (1 - m["judged@10"]):.1f} of 10 per query)')

    show_example(model, run, queries, qrels)