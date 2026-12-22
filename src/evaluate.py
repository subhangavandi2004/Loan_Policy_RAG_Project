import sys, json
sys.path.insert(0, ".")
from data.policy_docs import DOCS, QA
from src.rag import Retriever

def evaluate(method):
    r = Retriever(DOCS, method)
    h1 = h3 = rr = 0
    for q, gold in QA:
        ids = [h[0] for h in r.search(q, 3)]
        h1 += ids[0] == gold
        h3 += gold in ids
        rr += 1 / (ids.index(gold) + 1) if gold in ids else 0
    n = len(QA)
    return {"method": method, "hit@1": round(h1 / n, 3), "hit@3": round(h3 / n, 3), "mrr": round(rr / n, 3)}

if __name__ == "__main__":
    rows = [evaluate(m) for m in ["tfidf", "bm25", "lsa", "hybrid"]]
    print(f"{len(QA)} questions, {len(DOCS)} notes")
    for row in rows:
        print(row)
    with open("data/retrieval_results.json", "w") as f:
        json.dump(rows, f, indent=1)
