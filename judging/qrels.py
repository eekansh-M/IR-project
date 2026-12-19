import pandas as pd

df = pd.read_csv("judged.csv", dtype={"product_id": str}, encoding="utf-8-sig")
with open("qrels.txt", "w", encoding="utf-8") as f:
    for _, r in df.iterrows():
        f.write(f"{r.qid} 0 {r.product_id} {int(r.grade)}\n")
        
print(df.groupby("qid").grade.value_counts().unstack(fill_value=0))