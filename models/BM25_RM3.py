# BM25 + RM3 on Amazon ESCI (US products), evaluated with nDCG@10, Recall@100, judged@10.
# Run from the project root:  C:\Users\eekan\anaconda3\envs\ir\python.exe models/BM25_RM3.py
import json, math, os, random, re, subprocess, sys
import pandas as pd
import pyarrow.parquet as pq
from pyserini.search.lucene import LuceneSearcher

DATA_DIR, CORPUS_DIR, INDEX_DIR, RUNS_DIR = 'data', 'indexes/esci_us_jsonl', 'indexes/esci_us', 'runs'
NUM_TEST_QUERIES = 1000   # sample size to keep runs fast; None = all test queries
SEED = 42
GRADES = {'E': 3, 'S': 2, 'C': 1, 'I': 0}


def clean(text):
    # None/NaN -> '' and strip HTML tags found in descriptions
    return '' if text is None or text != text else re.sub(r'<[^>]+>', ' ', str(text))


def build_corpus():
    # One JSON line per US product: title + description + bullet points
    corpus_file = os.path.join(CORPUS_DIR, 'docs.jsonl')
    if os.path.exists(corpus_file):
        return
    # Read the 1 GB file in batches of 50k rows (loading it all at once runs out of memory)
    parquet = pq.ParquetFile(os.path.join(DATA_DIR, 'shopping_queries_dataset_products.parquet'))
    os.makedirs(CORPUS_DIR, exist_ok=True)
    with open(corpus_file, 'w', encoding='utf-8') as f:
        for batch in parquet.iter_batches(batch_size=50_000):
            for r in batch.to_pandas().itertuples():
                if r.product_locale == 'us':
                    text = ' '.join([clean(r.product_title), clean(r.product_description), clean(r.product_bullet_point)])
                    f.write(json.dumps({'id': r.product_id, 'contents': text}) + '\n')


def build_index():
    # --storeDocvectors is required by RM3; --storeRaw lets us print product text
    if not os.path.exists(INDEX_DIR):
        subprocess.run([sys.executable, '-m', 'pyserini.index.lucene', '--collection', 'JsonCollection',
                        '--input', CORPUS_DIR, '--index', INDEX_DIR, '--generator', 'DefaultLuceneDocumentGenerator',
                        '--threads', '4', '--storeDocvectors', '--storeRaw'], check=True)


def load_queries_and_qrels():
    # US test queries from the small (cleaner) version; qrels[qid][product_id] = grade
    ex = pd.read_parquet(os.path.join(DATA_DIR, 'shopping_queries_dataset_examples.parquet'))
    ex = ex[(ex.product_locale == 'us') & (ex.split == 'test') & (ex.small_version == 1)]
    queries, qrels = {}, {}
    for r in ex.itertuples():
        queries[str(r.query_id)] = r.query
        qrels.setdefault(str(r.query_id), {})[r.product_id] = GRADES[r.esci_label]
    if NUM_TEST_QUERIES:
        random.seed(SEED)
        queries = {q: queries[q] for q in random.sample(sorted(queries), NUM_TEST_QUERIES)}
    return queries, qrels


def run_search(searcher, queries, name, k=100):
    # Returns {qid: [product_id, ...]} best-first and saves it in TREC run format
    qids = list(queries)
    results = searcher.batch_search([queries[q] for q in qids], qids, k=k, threads=4)
    run = {q: [hit.docid for hit in results[q]] for q in qids}
    os.makedirs(RUNS_DIR, exist_ok=True)
    with open(os.path.join(RUNS_DIR, f'{name}.txt'), 'w') as f:
        for q in qids:
            for rank, hit in enumerate(results[q], start=1):
                f.write(f'{q} Q0 {hit.docid} {rank} {hit.score:.4f} {name}\n')
    return run


# Unlabeled products count as grade 0 (non-relevant), as in the class notebook.
# judged@10 shows how often the top 10 contains such unlabeled products.
def ndcg_at_k(ranked, rels, k=10):
    dcg = sum((2 ** rels.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1))
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else None


def recall_at_k(ranked, rels, k=100):
    relevant = {d for d, g in rels.items() if g > 0}   # E, S, C are relevant
    return sum(d in relevant for d in ranked[:k]) / len(relevant) if relevant else None


def judged_at_k(ranked, rels, k=10):
    return sum(d in rels for d in ranked[:k]) / k


def evaluate(run, qrels):
    # Mean of each metric over queries, skipping queries where it is undefined
    metrics = {'nDCG@10': ndcg_at_k, 'Recall@100': recall_at_k, 'judged@10': judged_at_k}
    out = {}
    for name, fn in metrics.items():
        vals = [v for q, ranked in run.items() if (v := fn(ranked, qrels[q])) is not None]
        out[name] = sum(vals) / len(vals)
    return out


if __name__ == '__main__':
    build_corpus()
    build_index()
    queries, qrels = load_queries_and_qrels()
    searcher = LuceneSearcher(INDEX_DIR)
    print(f'{searcher.num_docs} documents indexed, {len(queries)} test queries')

    # BM25 (k1=0.9, b=0.4) + RM3 with Pyserini defaults: fb_terms=10, fb_docs=10, original_query_weight=0.5
    searcher.set_rm3()
    run = run_search(searcher, queries, 'bm25_rm3')

    m = evaluate(run, qrels)
    print(f'BM25+RM3  nDCG@10={m["nDCG@10"]:.4f}  Recall@100={m["Recall@100"]:.4f}  judged@10={m["judged@10"]:.4f}')

    qid = next(iter(queries))   # sanity check: top 5 for one query
    print(f'\nExample query: "{queries[qid]}"')
    for d in run[qid][:5]:
        text = json.loads(searcher.doc(d).raw())['contents'][:80]
        print(f'  {d}  grade={qrels[qid].get(d, "unlabeled")}  {text}')
