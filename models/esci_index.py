"""
Builds a Pyserini (Lucene) index of the US ESCI products.

Run:
    python esci_index.py --data_dir esci-data/shopping_queries_dataset --out_dir esci_us
    # optional: --small_only  (products judged for the reduced Task-1 queries)

Output:
    esci_us/corpus/docs.jsonl   one JSON per product: {"id","contents"}
    esci_us/index/              Lucene index (positions, docvectors, raw stored -> RM3 works)
"""
import argparse, json, os, re, subprocess, sys
import pandas as pd

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def clean(x) -> str:
    """Strip HTML tags/entities and collapse whitespace; None/NaN -> ''."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    x = TAG_RE.sub(" ", str(x))
    x = x.replace("&nbsp;", " ").replace("&amp;", "&").replace("&quot;", '"')
    return WS_RE.sub(" ", x).strip()


def build_corpus(data_dir: str, small_only: bool) -> pd.DataFrame:
    prods = pd.read_parquet(os.path.join(data_dir, "shopping_queries_dataset_products.parquet"))
    prods = prods[prods["product_locale"] == "us"].copy()

    if small_only:
        ex = pd.read_parquet(os.path.join(data_dir, "shopping_queries_dataset_examples.parquet"))
        ex = ex[(ex["small_version"] == 1) & (ex["product_locale"] == "us")]
        prods = prods[prods["product_id"].isin(ex["product_id"].unique())]

    # product_id is unique within a locale, so after the filter it is a safe doc id
    assert prods["product_id"].is_unique, "duplicate product_id within US locale"

    title = prods["product_title"].map(clean)
    bullets = prods["product_bullet_point"].map(clean)
    desc = prods["product_description"].map(clean)
    prods["contents"] = (title + " " + bullets + " " + desc).str.strip()
    prods = prods[prods["contents"] != ""]
    return prods[["product_id", "contents"]]


def write_jsonl(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for pid, text in zip(df["product_id"], df["contents"]):
            f.write(json.dumps({"id": pid, "contents": text}, ensure_ascii=False) + "\n")


def run_index(corpus_dir: str, index_dir: str, threads: int) -> None:
    cmd = [
        sys.executable, "-m", "pyserini.index.lucene",
        "--collection", "JsonCollection",
        "--input", corpus_dir,
        "--index", index_dir,
        "--generator", "DefaultLuceneDocumentGenerator",
        "--threads", str(threads),
        "--storePositions", "--storeDocvectors", "--storeRaw",
    ]
    subprocess.run(cmd, check=True)


def sanity_check(index_dir: str) -> None:
    from pyserini.search.lucene import LuceneSearcher
    s = LuceneSearcher(index_dir)
    print(f"Indexed docs: {s.num_docs:,}")
    # Pyserini defaults
    s.set_bm25(0.9, 0.4)
    for q in ["kind bark", "foster dog mom shirt", "pogo ball for kids"]:
        hits = s.search(q, k=3)
        print(f"\nQ: {q}")
        for h in hits:
            print(f"  {h.docid}  {h.score:.2f}  {json.loads(h.lucene_document.get('raw'))['contents'][:80]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="esci_us")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--small_only", action="store_true")
    a = ap.parse_args()

    df = build_corpus(a.data_dir, a.small_only)
    print(f"US products to index: {len(df):,}")
    corpus_dir = os.path.join(a.out_dir, "corpus")
    write_jsonl(df, os.path.join(corpus_dir, "docs.jsonl"))
    index_dir = os.path.join(a.out_dir, "index")
    run_index(corpus_dir, index_dir, a.threads)
    sanity_check(index_dir)