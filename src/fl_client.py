"""
fl_client.py
------------
Represents one simulated bank: loads its shard, applies the shared global
scaler to numeric features, keeps categorical features as integer indices
for the embedding layers, and trains locally using Base Paper 2's
effective-number-of-samples weighted loss (Eq. 19-20).
"""

import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from config import DATA_DIR
from model import CreditRiskEmbeddingMLP, get_state_dict_copy, set_state_dict

LOCAL_EPOCHS = 3
BATCH_SIZE = 128
LEARNING_RATE = 0.01
BETA = 0.999  # FedScFc Eq. 19 hyperparameter


def load_global_scaler():
    with open(f"{DATA_DIR}/global_scaler.json") as f:
        info = json.load(f)
    return info["numeric_columns"], np.array(info["mean"]), np.array(info["scale"])


def load_categorical_meta():
    with open(f"{DATA_DIR}/categorical_vocabs.json") as f:
        info = json.load(f)
    return info["columns"], info["vocab_sizes"]


def effective_number_weights(y_train: torch.Tensor, beta: float = BETA):
    """FedScFc Eq. 19-20: weight_y = 1 / E_y, normalized to sum to 2."""
    n0 = max(float((y_train == 0).sum().item()), 1.0)
    n1 = max(float((y_train == 1).sum().item()), 1.0)
    E0 = (1 - beta ** n0) / (1 - beta)
    E1 = (1 - beta ** n1) / (1 - beta)
    w0, w1 = 1.0 / E0, 1.0 / E1
    total = w0 + w1
    return w0 / total * 2, w1 / total * 2


class BankClient:
    def __init__(self, name: str):
        self.name = name
        df = pd.read_csv(f"{DATA_DIR}/{name}.csv")

        numeric_cols, mean, scale = load_global_scaler()
        cat_cols, vocab_sizes = load_categorical_meta()
        self.numeric_cols = numeric_cols
        self.cat_cols = sorted(cat_cols)
        self.vocab_sizes = vocab_sizes

        y = df["target"].values.astype(np.float32)
        X_numeric = df[numeric_cols].values.astype(np.float32)
        X_numeric = (X_numeric - mean) / scale
        X_categorical = {c: df[c].values.astype(np.int64) for c in self.cat_cols}

        idx = np.arange(len(df))
        idx_train, idx_test = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)

        self.X_train_num = torch.tensor(X_numeric[idx_train], dtype=torch.float32)
        self.X_test_num = torch.tensor(X_numeric[idx_test], dtype=torch.float32)
        self.X_train_cat = {c: torch.tensor(v[idx_train]) for c, v in X_categorical.items()}
        self.X_test_cat = {c: torch.tensor(v[idx_test]) for c, v in X_categorical.items()}
        self.y_train = torch.tensor(y[idx_train]).unsqueeze(1)
        self.y_test = torch.tensor(y[idx_test]).unsqueeze(1)

        self.n_samples = len(self.X_train_num)
        self.numeric_dim = X_numeric.shape[1]

        self.w0, self.w1 = effective_number_weights(self.y_train)

    def _build_model(self):
        return CreditRiskEmbeddingMLP(self.numeric_dim, self.vocab_sizes)

    def local_train(self, global_state_dict: dict) -> dict:
        model = self._build_model()
        set_state_dict(model, global_state_dict)
        model.train()

        optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
        n = self.n_samples

        for epoch in range(LOCAL_EPOCHS):
            perm = torch.randperm(n)
            for i in range(0, n, BATCH_SIZE):
                idx = perm[i:i + BATCH_SIZE]
                xb_num = self.X_train_num[idx]
                xb_cat = {c: v[idx] for c, v in self.X_train_cat.items()}
                yb = self.y_train[idx]

                sample_weights = torch.where(yb == 1, self.w1, self.w0)

                optimizer.zero_grad()
                out = model(xb_num, xb_cat)
                loss = F.binary_cross_entropy_with_logits(out, yb, weight=sample_weights)
                loss.backward()
                optimizer.step()

        return get_state_dict_copy(model)

    def evaluate(self, state_dict: dict) -> float:
        model = self._build_model()
        set_state_dict(model, state_dict)
        model.eval()
        with torch.no_grad():
            logits = model(self.X_test_num, self.X_test_cat)
            preds = (torch.sigmoid(logits) > 0.5).float()
            acc = (preds == self.y_test).float().mean().item()
        return acc
