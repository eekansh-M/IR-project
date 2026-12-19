# Pools the top K products from BM25, BM25+RM3 and QLD for our own queries, for manual judging.
# Run:  C:\Users\eekan\anaconda3\envs\ir\python.exe models/evaluation.py
import json, random, csv, os
import pandas as pd
from bm25 import BM25Model, ensure_index, PROJECT_DIR, RUNS_DIR   # same index and paths as bm25.py / BM25_RM3.py

model = BM25Model(ensure_index())   # esci_us/index (was "indexes/esci_us", which does not exist)
searcher = model.searcher
JUDGE_DIR = os.path.join(PROJECT_DIR, "judging")   # to_judge.csv and pool_sources.csv go here
os.makedirs(JUDGE_DIR, exist_ok=True)
os.makedirs(RUNS_DIR, exist_ok=True)

# Tuned settings: best row (first) of the tuning tables written by BM25_RM3.py
best_bm25 = pd.read_csv(os.path.join(RUNS_DIR, "tune_bm25.csv")).iloc[0]
best_rm3 = pd.read_csv(os.path.join(RUNS_DIR, "tune_rm3.csv")).iloc[0]
K1, B = float(best_bm25["k1"]), float(best_bm25["b"])
FB_DOCS, FB_TERMS, QUERY_WEIGHT = int(best_rm3["fb_docs"]), int(best_rm3["fb_terms"]), float(best_rm3["query_weight"])
QLD_MU = 1000   # Dirichlet smoothing; Pyserini's default (QLD was not tuned)

queries = {
    "Q1":  "gray jacket",
    "Q2":  "green spider man shirt",
    "Q3":  "waterproof hiking boots women wide toe box",
    "Q4":  "adidas soccer ball",
    "Q5":  "wooden rocking chair",
    "Q6":  "woolen fleece sweater",
    "Q7":  "Apple - MacBook Air 13-inch Laptop - M5 chip with 10-core CPU and 8-core GPU - 16GB Memory - 512GB SSD - Sky Blue",
    "Q8":  "hollister 30L 30W blue baggy jeans",
    "Q9":  "shimmering gold earrings for prom party",
    "Q10": "H&M men's black small cardigan",
}

K = 15          # pool depth: top K from each model gets judged
RUN_DEPTH = 100 # how many results each run file keeps for evaluation
random.seed(42) # makes the shuffled judging order reproducible

def configure(mode):
    searcher.unset_rm3()
    if mode == "bm25":
        searcher.set_bm25(k1=K1, b=B)
    elif mode == "rm3":
        searcher.set_bm25(k1=K1, b=B)
        model.use_rm3(fb_terms=FB_TERMS, fb_docs=FB_DOCS, original_query_weight=QUERY_WEIGHT)
    elif mode == "qld":
        searcher.set_qld(mu=QLD_MU)
    else:
        raise ValueError(f"unknown mode: {mode}")

print(f"BM25 k1={K1}, b={B} | RM3 fb_docs={FB_DOCS}, fb_terms={FB_TERMS}, weight={QUERY_WEIGHT} | QLD mu={QLD_MU}")

pool = {qid: set() for qid in queries}
sources = {qid: {} for qid in queries}   # which models retrieved each doc (kept out of the judging file)

for mode in ["bm25", "rm3", "qld"]:
    configure(mode)
    with open(os.path.join(RUNS_DIR, f"judge_run_{mode}.txt"), "w", encoding="utf-8") as run:
        for qid, q in queries.items():
            hits = searcher.search(q, k=RUN_DEPTH)
            for rank, h in enumerate(hits, 1):
                run.write(f"{qid} Q0 {h.docid} {rank} {h.score:.4f} {mode}\n")
            for h in hits[:K]:
                pool[qid].add(h.docid)
                sources[qid].setdefault(h.docid, []).append(mode)

# Blind judging file: no model names, shuffled order
with open(os.path.join(JUDGE_DIR, "to_judge.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["qid", "query", "product_id", "contents", "grade", "notes"])
    for qid, docs in pool.items():
        docs = sorted(docs)
        random.shuffle(docs)
        for d in docs:
            raw = json.loads(searcher.doc(d).raw())
            w.writerow([qid, queries[qid], d, raw.get("contents", "")[:500], "", ""])

# Separate file recording which model(s) found each doc, for analysis after judging
with open(os.path.join(JUDGE_DIR, "pool_sources.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["qid", "product_id", "retrieved_by"])
    for qid, docmap in sources.items():
        for d, modes in sorted(docmap.items()):
            w.writerow([qid, d, "+".join(modes)])

for qid in queries:
    print(qid, len(pool[qid]), "products to judge")