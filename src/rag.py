"""Small retrieval-augmented question answering over loan policy notes.

Retrieval options: tfidf, bm25, lsa (SVD on TF-IDF) and hybrid
(reciprocal rank fusion of bm25 and lsa). Answers are grounded in retrieved text.
"""
import os
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

STOP = set("a an the of to is are was be for in on at by it its i my me do does did can how what which who when why if or and as with this that from will than not".split())

def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\\s+", text) if s.strip()]

class Retriever:
    def __init__(self, docs, method="hybrid", n_components=12):
        self.ids = [d[0] for d in docs]
        self.texts = [d[1] for d in docs]
        self.method = method
        self.tfidf = TfidfVectorizer(tokenizer=tokens, lowercase=False, ngram_range=(1, 2), sublinear_tf=True, token_pattern=None)
        self.X = self.tfidf.fit_transform(self.texts)
        self.bm25 = BM25Okapi([tokens(t) for t in self.texts])
        k = min(n_components, self.X.shape[0] - 1)
        self.svd = TruncatedSVD(n_components=k, random_state=0)
        Z = self.svd.fit_transform(self.X)
        self.Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)

    def _scores(self, query):
        q = self.tfidf.transform([query])
        s_tfidf = (self.X @ q.T).toarray().ravel()
        s_bm25 = np.array(self.bm25.get_scores(tokens(query)))
        z = self.svd.transform(q)
        z = z / (np.linalg.norm(z) + 1e-9)
        s_lsa = self.Z @ z.ravel()
        return s_tfidf, s_bm25, s_lsa

    def search(self, query, k=3):
        s_tfidf, s_bm25, s_lsa = self._scores(query)
        if self.method == "tfidf":
            score = s_tfidf
        elif self.method == "bm25":
            score = s_bm25
        elif self.method == "lsa":
            score = s_lsa
        else:
            score = np.zeros(len(self.ids))
            for scores in (s_bm25, s_lsa):
                order = np.argsort(-scores)
                for rank, i in enumerate(order):
                    score[i] += 1.0 / (60 + rank)
        order = np.argsort(-score)[:k]
        return [(self.ids[i], self.texts[i], float(score[i])) for i in order]

def extractive_answer(query, hits, n=2):
    q = set(tokens(query))
    sents = []
    for doc_id, text, _ in hits[:2]:
        for sentence in split_sentences(text):
            sents.append((len(q & set(tokens(sentence))), doc_id, sentence))
    sents.sort(key=lambda x: -x[0])
    return " ".join(s for _, _, s in sents[:n])

def llm_answer(query, hits):
    import anthropic
    context = "\\n".join(f"[{doc_id}] {text}" for doc_id, text, _ in hits)
    msg = anthropic.Anthropic().messages.create(
        model=os.environ.get("RAG_MODEL", "claude-sonnet-5-5"),
        max_tokens=300,
        system="Answer only from the policy notes given. Cite the note id in square brackets. If the notes do not contain the answer, say so.",
        messages=[{"role": "user", "content": f"Notes:\\n{context}\\n\\nQuestion: {query}"}],
    )
    return msg.content[0].text

def answer(retriever, query, k=3):
    hits = retriever.search(query, k)
    if not any(token in retriever.tfidf.vocabulary_ for token in tokens(query)):
        return {"answer": "I could not find this in the policy notes.", "sources": []}
    result = llm_answer(query, hits) if os.environ.get("ANTHROPIC_API_KEY") else extractive_answer(query, hits)
    return {"answer": result, "sources": [hit[0] for hit in hits]}
