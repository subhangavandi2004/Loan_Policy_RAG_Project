# Loan Policy RAG Assistant + PyTorch Default Model

This repository contains a Python question-answering service over 20 simulated lending-policy notes, using TF-IDF, BM25, LSA, and hybrid reciprocal-rank fusion retrieval. It also includes a PyTorch loan-default prediction experiment compared with logistic regression.

## Project contents
- `src/rag.py` — retrieval and grounded answer generation
- `src/api.py` — FastAPI `/ask` and `/health` endpoints
- `src/evaluate.py` — retrieval evaluation
- `src/pytorch_default_model.py` — simulated loan model experiment
- `data/policy_docs.py` — simulated policy notes and evaluation questions
- `tests/test_rag.py` — automated tests

## Setup
```bash
pip install -r requirements.txt
python src/evaluate.py
python src/pytorch_default_model.py
pytest -q
uvicorn src.api:app --reload
```

The data is synthetic and for demonstration only. The recorded retrieval evaluation uses 40 paraphrased questions. The hybrid method reports hit@3 of 0.950 and MRR of 0.838. The PyTorch model's reported test ROC-AUC is 0.743, compared with 0.744 for logistic regression; it did not outperform the baseline.

If `ANTHROPIC_API_KEY` is set and the optional `anthropic` package is installed, retrieved passages can be sent to an LLM. Otherwise, the project uses extractive answers.
