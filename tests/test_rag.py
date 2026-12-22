from fastapi.testclient import TestClient
from data.policy_docs import DOCS, QA
from src.rag import Retriever, tokens, answer
from src.api import app

r = Retriever(DOCS, "hybrid")

def test_tokens_drop_stopwords():
    assert "the" not in tokens("the loan")

def test_known_question_finds_right_note():
    assert r.search("After how many days overdue is an account treated as bad?", 3)[0][0] == "default_definition"

def test_hit_at_3_floor():
    hits = sum(g in [h[0] for h in r.search(q, 3)] for q, g in QA)
    assert hits / len(QA) >= 0.9

def test_gold_ids_exist():
    ids = {d[0] for d in DOCS}
    assert all(g in ids for _, g in QA)

def test_unrelated_question_is_refused():
    out = answer(r, "zzzz qqqq", 3)
    assert out["sources"] == []

def test_api_returns_sources():
    c = TestClient(app)
    res = c.post("/ask", json={"question": "Is there a fee if I pay off my floating loan early?"}).json()
    assert "prepayment" in res["sources"]
    assert c.get("/health").json()["status"] == "ok"
