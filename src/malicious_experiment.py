"""
malicious_experiment.py
------------------------
Base Paper 1 (FedDSV), Section VI-B7: Low-Quality Detection experiment.

Flips a fraction of one bank's labels (simulating corrupted/malicious data),
keeps all banks statically active (isolating the quality effect from
dynamic-participation effects), and re-runs Shapley scoring. The corrupted
bank should end up with a lower cumulative Shapley Value than honest banks.
"""

import json
import numpy as np
import torch

from config import DATA_DIR, BANK_NAMES
from fl_client import BankClient
from fl_server import (
    NUM_ROUNDS, GLOBAL_SEED, load_global_validation_set, aggregate_subset,
    compute_round_shapley, utility,
)
from model import CreditRiskEmbeddingMLP, get_state_dict_copy

FLIP_FRACTION = 0.5
MALICIOUS_BANK = "Bank_West"


def make_malicious_client(name: str, flip_fraction: float) -> BankClient:
    client = BankClient(name)
    n = len(client.y_train)
    n_flip = int(n * flip_fraction)
    rng = np.random.RandomState(123)
    flip_idx = rng.choice(n, size=n_flip, replace=False)
    client.y_train[flip_idx] = 1 - client.y_train[flip_idx]
    return client


def run_experiment():
    torch.manual_seed(GLOBAL_SEED)
    np.random.seed(GLOBAL_SEED)
    clients = {}
    for name in BANK_NAMES:
        if name == MALICIOUS_BANK:
            clients[name] = make_malicious_client(name, FLIP_FRACTION)
            print(f"  -> {name} is MALICIOUS ({FLIP_FRACTION*100:.0f}% labels flipped)")
        else:
            clients[name] = BankClient(name)

    n_samples = {name: c.n_samples for name, c in clients.items()}
    X_val_num, X_val_cat, y_val, numeric_dim, vocab_sizes = load_global_validation_set()

    global_model = CreditRiskEmbeddingMLP(numeric_dim, vocab_sizes)
    global_state = get_state_dict_copy(global_model)

    cumulative_shapley = {name: 0.0 for name in BANK_NAMES}
    history = []

    for r in range(1, NUM_ROUNDS + 1):
        active_names = list(BANK_NAMES)
        local_states = {name: clients[name].local_train(global_state) for name in active_names}
        global_state = aggregate_subset(active_names, local_states, n_samples)
        round_shapley = compute_round_shapley(active_names, local_states, n_samples,
                                               X_val_num, X_val_cat, y_val, numeric_dim, vocab_sizes)
        for name in BANK_NAMES:
            cumulative_shapley[name] += round_shapley.get(name, 0.0)

        round_auc = utility(global_state, X_val_num, X_val_cat, y_val, numeric_dim, vocab_sizes)
        history.append({
            "round": r,
            "global_val_auc": round_auc,
            "round_shapley": round_shapley,
            "cumulative_shapley": dict(cumulative_shapley),
        })
        print(f"Round {r:2d} | val AUC: {round_auc:.4f} | "
              f"round SV: {({k: round(v, 4) for k, v in round_shapley.items()})}")

    return history


if __name__ == "__main__":
    print("Running low-quality / malicious-bank detection experiment...")
    history = run_experiment()

    final_scores = history[-1]["cumulative_shapley"]
    ranking = sorted(final_scores.items(), key=lambda x: -x[1])

    print("\nFinal contribution ranking (highest to lowest trust):")
    for i, (name, score) in enumerate(ranking, 1):
        flag = "  <-- MALICIOUS (flipped labels)" if name == MALICIOUS_BANK else ""
        print(f"  {i}. {name}: {score:.4f}{flag}")

    malicious_rank = [i for i, (name, _) in enumerate(ranking, 1) if name == MALICIOUS_BANK][0]
    if malicious_rank == len(BANK_NAMES):
        print(f"\nMalicious bank ranked {malicious_rank} out of {len(BANK_NAMES)} "
              f"(lower cumulative SV = correctly identified as low-quality contributor)")
    else:
        print(f"\nMalicious bank ranked {malicious_rank} out of {len(BANK_NAMES)} "
              f"(not the clean lowest this run -- see report notes on variance)")

    with open(f"{DATA_DIR}/malicious_experiment_result.json", "w") as f:
        json.dump({
            "malicious_bank": MALICIOUS_BANK, "flip_fraction": FLIP_FRACTION,
            "history": history, "final_ranking": ranking,
        }, f, indent=2)
