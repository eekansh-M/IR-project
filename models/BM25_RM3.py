# BM25 + RM3 on Amazon ESCI (US products), evaluated with nDCG@10, Recall@100, judged@10.
# Index, queries, metrics and the BM25 model all come from bm25.py, so both models are run the same way.
# Run:  C:\Users\eekan\anaconda3\envs\ir\python.exe models/BM25_RM3.py
from bm25 import BM25Model, ensure_index, load_queries_and_qrels, evaluate, show_example

NUM_TEST_QUERIES = 1000   # sample size to keep runs fast; 0 = all test queries
SEED = 42

if __name__ == '__main__':
    index_dir = ensure_index()
    queries, qrels = load_queries_and_qrels(num_queries=NUM_TEST_QUERIES, seed=SEED)

    # BM25 (k1=0.9, b=0.4) + RM3 with Pyserini defaults: 10 expansion terms, 10 feedback docs, weight 0.5
    model = BM25Model(index_dir).use_rm3(fb_terms=10, fb_docs=10, original_query_weight=0.5)
    print(f'{model.searcher.num_docs:,} documents indexed, {len(queries)} test queries')

    run = model.run(queries, name='bm25_rm3')
    m = evaluate(run, qrels)
    print(f'BM25+RM3  nDCG@10={m["nDCG@10"]:.4f}  Recall@100={m["Recall@100"]:.4f}  judged@10={m["judged@10"]:.4f}')
    show_example(model, run, queries, qrels)
