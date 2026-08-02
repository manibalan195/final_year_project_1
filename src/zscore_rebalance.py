"""
zscore_rebalance.py
--------------------
Base Paper 2 (FedScFc), Section IV-B: Modified Z-score global rebalancing,
adapted for binary classification (see PROJECT_DEEP_DIVE.md Section 3.2).

The server pools class counts across all banks, computes a signed modified
Z-score, and classifies each class as globally majority or minority. Banks
then locally down-sample majority rows / oversample minority rows.
Gaussian jitter for oversampling is applied ONLY to true numeric columns,
never to the integer-encoded categorical columns (jittering those would
turn a valid category index into a meaningless non-integer value).
"""

import json
import numpy as np
import pandas as pd

from config import DATA_DIR, BANK_NAMES


def modified_zscore_signed(counts: np.ndarray) -> np.ndarray:
    """Signed version of FedScFc Eq. 14, adapted for c=2 classes (see deep-dive doc)."""
    median = np.median(counts)
    mad = np.median(np.abs(counts - median))
    if mad == 0:
        mad = 1e-6
    return (counts - median) / mad


def rebalance_client(df: pd.DataFrame, h_down: float, h_aug: float, global_class_z: dict,
                      numeric_cols: list, target_col="target") -> pd.DataFrame:
    frames = []
    for cls in df[target_col].unique():
        cls_df = df[df[target_col] == cls]
        z = global_class_z[cls]
        if z > h_down:
            cls_df = cls_df.sample(frac=0.6, random_state=42)
        elif z < h_aug:
            n_extra = int(len(cls_df) * 0.6)
            extra = cls_df.sample(n=n_extra, replace=True, random_state=42).copy()
            if numeric_cols:
                noise = np.random.normal(0, 0.01, size=extra[numeric_cols].shape)
                extra[numeric_cols] = extra[numeric_cols].values * (1 + noise)
            cls_df = pd.concat([cls_df, extra], ignore_index=True)
        frames.append(cls_df)
    return pd.concat(frames, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)


def main():
    with open(f"{DATA_DIR}/feature_meta.json") as f:
        meta = json.load(f)
    numeric_cols = meta["numeric_columns"]

    all_counts = {0: 0, 1: 0}
    per_bank_df = {}
    for name in BANK_NAMES:
        df = pd.read_csv(f"{DATA_DIR}/{name}.csv")
        per_bank_df[name] = df
        for cls, cnt in df["target"].value_counts().items():
            all_counts[cls] += cnt

    classes = sorted(all_counts.keys())
    counts_arr = np.array([all_counts[c] for c in classes], dtype=float)
    z = modified_zscore_signed(counts_arr)
    h_down, h_aug = 0.0, -0.0
    global_class_z = {cls: z[i] for i, cls in enumerate(classes)}

    print(f"Global class counts: {all_counts}")
    print(f"Modified Z-scores (signed): {global_class_z}")

    summary = {}
    for name in BANK_NAMES:
        df = per_bank_df[name]
        rebalanced = rebalance_client(df, h_down, h_aug, global_class_z, numeric_cols)
        out_path = f"{DATA_DIR}/{name}_rebalanced.csv"
        rebalanced.to_csv(out_path, index=False)
        before = df["target"].value_counts(normalize=True).to_dict()
        after = rebalanced["target"].value_counts(normalize=True).to_dict()
        summary[name] = {"before": before, "after": after, "n_before": len(df), "n_after": len(rebalanced)}
        print(f"  {name}: before={before} (n={len(df)})  ->  after={after} (n={len(rebalanced)})")

    with open(f"{DATA_DIR}/rebalance_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)


if __name__ == "__main__":
    main()
