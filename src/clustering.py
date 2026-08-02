"""
clustering.py
-------------
Base Paper 2 (FedScFc), Section IV-C: distribution-similarity clustering.

Each bank computes the top-1 RIGHT singular vector (feature-space direction
-- see PROJECT_DEEP_DIVE.md Section 3.3 for why this is the correct fix vs.
the paper's ambiguous "left singular vector" wording) of its own NUMERIC
feature matrix, sends only that vector to the server, and the server
clusters banks by pairwise principal angle. Categorical (embedding-index)
columns are excluded from this since integer category codes have no
meaningful magnitude/geometry to compute a subspace over.
"""

import json
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from config import DATA_DIR, BANK_NAMES

Q = 1


def top_singular_vector(X: np.ndarray, q: int = Q) -> np.ndarray:
    X_centered = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
    return Vt[:q, :].T


def principal_angle(u_i: np.ndarray, u_j: np.ndarray) -> float:
    a, b = u_i[:, 0], u_j[:, 0]
    cos_sim = np.abs(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    return np.arccos(cos_sim)


def main():
    with open(f"{DATA_DIR}/feature_meta.json") as f:
        meta = json.load(f)
    numeric_cols = meta["numeric_columns"]

    singular_vectors = {}
    for name in BANK_NAMES:
        df = pd.read_csv(f"{DATA_DIR}/{name}.csv")
        X = df[numeric_cols].values.astype(float)
        singular_vectors[name] = top_singular_vector(X)
        print(f"{name}: computed top-{Q} singular vector, shape {singular_vectors[name].shape}")

    n = len(BANK_NAMES)
    angle_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            a = principal_angle(singular_vectors[BANK_NAMES[i]], singular_vectors[BANK_NAMES[j]])
            angle_matrix[i, j] = a
            angle_matrix[j, i] = a

    print("\nPairwise principal angle matrix (radians, smaller = more similar):")
    print(pd.DataFrame(angle_matrix, index=BANK_NAMES, columns=BANK_NAMES).round(3))

    condensed = squareform(angle_matrix, checks=False)
    Z = linkage(condensed, method="average")
    cluster_labels = fcluster(Z, t=2, criterion="maxclust")

    clusters = {}
    for name, label in zip(BANK_NAMES, cluster_labels):
        clusters.setdefault(int(label), []).append(name)

    print("\nResulting clusters:")
    for label, members in clusters.items():
        print(f"  Cluster {label}: {members}")

    with open(f"{DATA_DIR}/clustering_result.json", "w") as f:
        json.dump({"angle_matrix": angle_matrix.tolist(), "bank_names": BANK_NAMES, "clusters": clusters}, f, indent=2)


if __name__ == "__main__":
    main()
