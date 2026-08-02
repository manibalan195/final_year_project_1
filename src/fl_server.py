"""
fl_server.py
------------
Server-side orchestration (Base Paper 1 / FedDSV):
  1. Dynamic participation: each round, a random subset of banks takes part.
  2. FedAvg aggregation over whichever banks are active that round.
  3. Per-round exact Shapley Value contribution scoring, using AUC-ROC on a
     neutral global validation set as the utility function U(S).
  4. Absent banks get sub-SV = 0 for that round (zero-element property).
  5. Cumulative Shapley Value per bank = sum of per-round sub-SVs.
"""

import itertools
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from config import DATA_DIR, BANK_NAMES
from model import CreditRiskEmbeddingMLP, get_state_dict_copy, set_state_dict, average_state_dicts
from fl_client import BankClient, load_global_scaler, load_categorical_meta

NUM_ROUNDS = 25
PARTICIPATION_PROB = 0.75
GLOBAL_SEED = 42


def load_global_validation_set():
    numeric_cols, mean, scale = load_global_scaler()
    cat_cols, vocab_sizes = load_categorical_meta()
    cat_cols = sorted(cat_cols)

    df = pd.read_csv(f"{DATA_DIR}/server_validation.csv")
    y = df["target"].values.astype(np.float32)
    X_numeric = df[numeric_cols].values.astype(np.float32)
    X_numeric = (X_numeric - mean) / scale
    X_cat = {c: torch.tensor(df[c].values.astype(np.int64)) for c in cat_cols}

    return (torch.tensor(X_numeric, dtype=torch.float32), X_cat,
            torch.tensor(y).unsqueeze(1), X_numeric.shape[1], vocab_sizes)


def utility(state_dict: dict, X_num, X_cat, y_val, numeric_dim: int, vocab_sizes: dict) -> float:
    """
    U(S) = AUC-ROC of the aggregated model on the server's neutral validation set.
    AUC, not accuracy: under class imbalance, accuracy saturates near the
    majority-class baseline almost immediately, making it nearly unable to
    distinguish good vs. bad banks. AUC is threshold-independent and far
    more sensitive to real separability differences.
    """
    if state_dict is None:
        return 0.5
    model = CreditRiskEmbeddingMLP(numeric_dim, vocab_sizes)
    set_state_dict(model, state_dict)
    model.eval()
    with torch.no_grad():
        logits = model(X_num, X_cat)
        probs = torch.sigmoid(logits).numpy().ravel()
    y_np = y_val.numpy().ravel()
    if len(np.unique(y_np)) < 2:
        return 0.5
    return roc_auc_score(y_np, probs)


def accuracy_metric(state_dict: dict, X_num, X_cat, y_val, numeric_dim: int, vocab_sizes: dict) -> float:
    if state_dict is None:
        return 0.0
    model = CreditRiskEmbeddingMLP(numeric_dim, vocab_sizes)
    set_state_dict(model, state_dict)
    model.eval()
    with torch.no_grad():
        logits = model(X_num, X_cat)
        preds = (torch.sigmoid(logits) > 0.5).float()
        acc = (preds == y_val).float().mean().item()
    return acc


def aggregate_subset(subset_names, local_states: dict, n_samples: dict):
    if len(subset_names) == 0:
        return None
    total = sum(n_samples[name] for name in subset_names)
    weights = [n_samples[name] / total for name in subset_names]
    state_dicts = [local_states[name] for name in subset_names]
    return average_state_dicts(state_dicts, weights)


def compute_round_shapley(active_names, local_states, n_samples, X_num, X_cat, y_val, numeric_dim, vocab_sizes):
    """Exact Shapley Value over active banks via permutation enumeration (FedDSV Eq. 5)."""
    if len(active_names) == 0:
        return {}
    utility_cache = {}

    def get_utility(subset_frozenset):
        if subset_frozenset not in utility_cache:
            agg_state = aggregate_subset(list(subset_frozenset), local_states, n_samples)
            utility_cache[subset_frozenset] = utility(agg_state, X_num, X_cat, y_val, numeric_dim, vocab_sizes)
        return utility_cache[subset_frozenset]

    shapley = {name: 0.0 for name in active_names}
    permutations = list(itertools.permutations(active_names))
    for perm in permutations:
        preceding = frozenset()
        for name in perm:
            preceding_with_i = preceding | {name}
            marginal = get_utility(preceding_with_i) - get_utility(preceding)
            shapley[name] += marginal
            preceding = preceding_with_i
    for name in shapley:
        shapley[name] /= len(permutations)
    return shapley


def run_federated_training():
    torch.manual_seed(GLOBAL_SEED)
    np.random.seed(GLOBAL_SEED)
    rng = np.random.RandomState(7)

    clients = {name: BankClient(name) for name in BANK_NAMES}
    n_samples = {name: c.n_samples for name, c in clients.items()}

    X_val_num, X_val_cat, y_val, numeric_dim, vocab_sizes = load_global_validation_set()

    global_model = CreditRiskEmbeddingMLP(numeric_dim, vocab_sizes)
    global_state = get_state_dict_copy(global_model)

    cumulative_shapley = {name: 0.0 for name in BANK_NAMES}
    history = []

    for r in range(1, NUM_ROUNDS + 1):
        active_names = [name for name in BANK_NAMES if rng.rand() < PARTICIPATION_PROB]
        if len(active_names) == 0:
            active_names = [BANK_NAMES[rng.randint(len(BANK_NAMES))]]

        local_states = {name: clients[name].local_train(global_state) for name in active_names}
        global_state = aggregate_subset(active_names, local_states, n_samples)

        round_shapley = compute_round_shapley(active_names, local_states, n_samples,
                                               X_val_num, X_val_cat, y_val, numeric_dim, vocab_sizes)
        for name in BANK_NAMES:
            cumulative_shapley[name] += round_shapley.get(name, 0.0)

        round_auc = utility(global_state, X_val_num, X_val_cat, y_val, numeric_dim, vocab_sizes)
        round_acc = accuracy_metric(global_state, X_val_num, X_val_cat, y_val, numeric_dim, vocab_sizes)

        history.append({
            "round": r,
            "active_banks": active_names,
            "global_val_accuracy": round_acc,
            "global_val_auc": round_auc,
            "round_shapley": {name: round_shapley.get(name, 0.0) for name in BANK_NAMES},
            "cumulative_shapley": dict(cumulative_shapley),
        })

        print(f"Round {r:2d} | active: {active_names} | "
              f"val acc: {round_acc:.4f} | val AUC: {round_auc:.4f} | "
              f"round SV: {({k: round(v, 4) for k, v in round_shapley.items()})}")

    return global_state, history, numeric_dim, vocab_sizes


if __name__ == "__main__":
    global_state, history, numeric_dim, vocab_sizes = run_federated_training()

    with open(f"{DATA_DIR}/training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    torch.save(global_state, f"{DATA_DIR}/final_global_model.pt")
    with open(f"{DATA_DIR}/model_meta.json", "w") as f:
        json.dump({"numeric_dim": numeric_dim, "vocab_sizes": vocab_sizes}, f)

    print("\nFinal cumulative Shapley values (bank trust/contribution ranking):")
    final = history[-1]["cumulative_shapley"]
    for name, val in sorted(final.items(), key=lambda x: -x[1]):
        print(f"  {name}: {val:.4f}")
