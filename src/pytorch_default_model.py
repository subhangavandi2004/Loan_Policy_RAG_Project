"""Loan default model in PyTorch, compared with logistic regression (simulated loans)."""
import json
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 7
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)


def make_loans(n=20000):
    income = rng.lognormal(10.6, 0.5, n)
    age = rng.integers(21, 60, n)
    score = np.clip(rng.normal(700, 70, n), 450, 900)
    dti = np.clip(rng.beta(2, 5, n) * 0.9, 0.02, 0.9)
    util = rng.beta(2, 3, n)
    late = rng.poisson(0.4, n)
    # default depends on a non-linear mix, so a flexible model has something to find
    z = (-2.3 - 0.012 * (score - 700) + 3.0 * dti ** 2 + 1.1 * util * (score < 650)
         + 0.35 * late + 0.8 * (dti > 0.45) * (util > 0.6) - 0.00001 * (income - 40000))
    p = 1 / (1 + np.exp(-z))
    y = rng.binomial(1, p)
    X = np.column_stack([income, age, score, dti, util, late])
    return X, y


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Dropout(0.1),
                               nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, x):
        return self.f(x).squeeze(1)


def main():
    X, y = make_loans()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=SEED)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = [sc.transform(a) for a in (Xtr, Xva, Xte)]
    t = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt)
    Xtr_t, ytr_t, Xva_t, Xte_t = t(Xtr), t(ytr), t(Xva), t(Xte)

    base = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    auc_lr = roc_auc_score(yte, base.predict_proba(Xte)[:, 1])

    model = Net(Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, bad = 0, None, 0
    for epoch in range(100):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            auc_va = roc_auc_score(yva, torch.sigmoid(model(Xva_t)).numpy())
        if auc_va > best + 1e-4:
            best, bad = auc_va, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        auc_nn = roc_auc_score(yte, torch.sigmoid(model(Xte_t)).numpy())
    res = {"n_loans": len(y), "default_rate": round(float(y.mean()), 3), "epochs_run": epoch + 1,
           "val_auc_best": round(best, 3), "test_auc_logistic": round(auc_lr, 3), "test_auc_pytorch": round(auc_nn, 3)}
    print(res)
    json.dump(res, open("data/pytorch_results.json", "w"), indent=1)

if __name__ == "__main__":
    main()
