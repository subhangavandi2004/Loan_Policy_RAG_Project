from fastapi import FastAPI
from pydantic import BaseModel
from data.policy_docs import DOCS
from src.rag import Retriever, answer

app = FastAPI(title="Loan policy RAG assistant")
retriever = Retriever(DOCS, "hybrid")

class Ask(BaseModel):
    question: str
    k: int = 3

@app.post("/ask")
def ask(body: Ask):
    return answer(retriever, body.question, body.k)

@app.get("/health")
def health():
    return {"status": "ok", "notes": len(DOCS)}
