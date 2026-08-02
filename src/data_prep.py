"""
data_prep.py
------------
Loads the RAW LendingClub dataset (.feather, ~151 columns), filters to
terminal loan outcomes, drops post-origination "leakage" columns, engineers
features, builds a shared vocabulary for categorical embeddings, fits a
GLOBAL numeric feature scaler, partitions into 4 simulated regional banks,
and carves out a neutral server-side validation set.

Run this FIRST, before anything else. It prints a full column report so you
can immediately see if your file's schema differs from what was expected.

NOTE: real LendingClub feather exports commonly store text-like columns as
pandas' `category` dtype (more memory-efficient for a multi-million-row
file). This version handles that correctly everywhere -- category columns
cannot have fillna() called with a brand-new value directly (pandas raises
a TypeError), so every categorical column is explicitly converted to a
plain object/string series first.

NOTE 2: for a multi-million-row file, we sample down to what we actually
need (a few thousand rows per bank) IMMEDIATELY after computing the region
split, before doing any expensive per-column processing (imputation, vocab
building, scaling). This keeps everything after that point fast even
though the source file itself is huge.
"""
import glob
import json
import os
import numpy as np
import pandas as pd

from config import DATA_DIR, RAW_DATA_DIR, BANK_NAMES, REGION_MAP

RANDOM_SEED = 42
SAMPLES_PER_BANK = 5000
GLOBAL_VAL_SIZE = 2000

# ---------------------------------------------------------------------------
# Column classification (see PROJECT_DEEP_DIVE.md Section 5 for full reasoning)
# ---------------------------------------------------------------------------
TARGET_COL = "loan_status"
TERMINAL_STATUSES = ["Fully Paid", "Charged Off"]

DROP_ALWAYS = [
    "id", "url", "emp_title", "title", "zip_code", "issue_d", "policy_code",
]

LEAKAGE_COLS = [
    "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries",
    "collection_recovery_fee", "last_pymnt_d", "last_pymnt_amnt",
    "next_pymnt_d", "last_credit_pull_d", "last_fico_range_high",
    "last_fico_range_low", "hardship_flag", "hardship_type",
    "hardship_reason", "hardship_status", "deferral_term", "hardship_amount",
    "hardship_start_date", "hardship_end_date", "payment_plan_start_date",
    "hardship_length", "hardship_dpd", "hardship_loan_status",
    "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount", "hardship_last_payment_amount",
    "debt_settlement_flag", "pymnt_plan",
]

CATEGORICAL_COLS = [
    "term", "grade", "sub_grade", "emp_length", "home_ownership",
    "verification_status", "purpose", "initial_list_status", "application_type",
]

REGION_SOURCE_COL = "addr_state"


def find_raw_file() -> str:
    candidates = glob.glob(os.path.join(RAW_DATA_DIR, "*.feather"))
    if not candidates:
        raise FileNotFoundError(
            f"No .feather file found in {RAW_DATA_DIR}. "
            "Place your LendingClub feather file there (any filename ending in .feather) and re-run."
        )
    if len(candidates) > 1:
        print(f"WARNING: multiple .feather files found, using the first: {candidates[0]}")
    return candidates[0]


def to_plain_string_series(series: pd.Series) -> pd.Series:
    """
    Safely convert ANY column (including pandas Categorical dtype, which
    cannot have fillna() called with a brand-new category) into a plain
    string series with missing values replaced by '__MISSING__'.
    """
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.astype("object")  # drops the categorical restriction
    series = series.where(series.notna(), "__MISSING__")
    return series.astype(str)


def region_for_state(state) -> str:
    if not isinstance(state, str):
        return "Other"
    state = state.strip().upper()
    for region, states in REGION_MAP.items():
        if state in states:
            return region
    return "Other"


def report_columns(df: pd.DataFrame):
    print("\n" + "=" * 70)
    print("COLUMN REPORT")
    print("=" * 70)
    expected = set(DROP_ALWAYS + LEAKAGE_COLS + CATEGORICAL_COLS + [TARGET_COL, REGION_SOURCE_COL])
    present = set(df.columns)
    missing_expected = expected - present
    if missing_expected:
        print(f"NOTE: {len(missing_expected)} expected columns not found in your file "
              f"(pipeline will proceed without them): {sorted(missing_expected)}")
    else:
        print("All expected special-purpose columns (target, leakage, categoricals, region) are present.")
    print(f"Total columns in file: {len(df.columns)}")
    print("=" * 70 + "\n")


def load_filter_and_split_region() -> pd.DataFrame:
    """Load, filter to terminal outcomes, compute region -- but do NOT yet
    do any expensive per-column processing (that happens after sampling)."""
    path = find_raw_file()
    print(f"Loading raw feather file: {path}")
    df = pd.read_feather(path)
    print(f"Raw shape: {df.shape}")
    report_columns(df)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COL}' not found. "
                          f"Available columns: {list(df.columns)}")

    df = df[df[TARGET_COL].astype(str).isin(TERMINAL_STATUSES)].copy()
    df["target"] = (df[TARGET_COL].astype(str) == "Fully Paid").astype(int)
    print(f"After filtering to terminal outcomes: {df.shape}, "
          f"target balance: {df['target'].value_counts(normalize=True).to_dict()}")

    if REGION_SOURCE_COL not in df.columns:
        raise ValueError(f"'{REGION_SOURCE_COL}' column not found — cannot build the regional bank split. "
                          "Check your file's column names.")
    state_str = to_plain_string_series(df[REGION_SOURCE_COL])
    df["region"] = state_str.apply(region_for_state)
    df = df[df["region"] != "Other"].copy()

    cols_to_drop = [c for c in (DROP_ALWAYS + [TARGET_COL, REGION_SOURCE_COL]) if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    return df


def sample_down_per_region(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sample only what we actually need per region, BEFORE any expensive
    per-column processing. This is what keeps the pipeline fast even when
    the source file has millions of rows.
    """
    per_region_val = GLOBAL_VAL_SIZE // len(REGION_MAP)
    target_per_region = SAMPLES_PER_BANK + per_region_val

    sampled_frames = []
    for region in REGION_MAP.keys():
        region_df = df[df["region"] == region]
        take_n = min(len(region_df), target_per_region)
        if take_n < target_per_region:
            print(f"  WARNING: {region} only has {len(region_df)} rows available "
                  f"(wanted {target_per_region}) — using all of them.")
        sampled_frames.append(region_df.sample(n=take_n, random_state=RANDOM_SEED))
    return pd.concat(sampled_frames, ignore_index=True)


def engineer_and_drop_leakage(df: pd.DataFrame) -> pd.DataFrame:
    """Now operating on the small sampled subset -- safe to do heavier per-column work."""
    if "earliest_cr_line" in df.columns:
        parsed = pd.to_datetime(df["earliest_cr_line"].astype(str), errors="coerce")
        anchor = pd.Timestamp("2020-01-01")
        df["credit_history_days"] = (anchor - parsed).dt.days
        med = df["credit_history_days"].median()
        df["credit_history_days"] = df["credit_history_days"].fillna(med if pd.notna(med) else 0.0)
        df = df.drop(columns=["earliest_cr_line"])

    cols_to_drop = [c for c in LEAKAGE_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    return df


def build_vocab(series: pd.Series) -> dict:
    """Global categorical vocabulary: string value -> integer index. 0 reserved for unknown/missing."""
    series = to_plain_string_series(series)
    uniques = sorted(series.unique().tolist())
    vocab = {"__UNK__": 0}
    for i, v in enumerate(uniques, start=1):
        vocab[v] = i
    return vocab


def encode_categorical(series: pd.Series, vocab: dict) -> pd.Series:
    series = to_plain_string_series(series)
    return series.map(lambda v: vocab.get(v, 0))


def main():
    df = load_filter_and_split_region()

    print(f"\nSampling down to ~{SAMPLES_PER_BANK} rows per bank "
          f"(+ {GLOBAL_VAL_SIZE} total for the server validation set) before further processing...")
    df = sample_down_per_region(df)
    print(f"Sampled shape: {df.shape}")

    df = engineer_and_drop_leakage(df)

    present_cat_cols = [c for c in CATEGORICAL_COLS if c in df.columns]
    numeric_cols = [c for c in df.columns if c not in present_cat_cols + ["target", "region"]]

    print(f"\nUsing {len(present_cat_cols)} categorical columns for embeddings: {present_cat_cols}")
    print(f"Using {len(numeric_cols)} numeric columns")

    # --- impute numeric missing values (median) ---
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if df[c].isna().all():
            df[c] = 0.0
        else:
            median = df[c].median()
            df[c] = df[c].fillna(median if pd.notna(median) else 0.0)

    # --- build global categorical vocabularies (across the sampled data) ---
    vocabs = {}
    for c in present_cat_cols:
        vocabs[c] = build_vocab(df[c])
        df[c] = encode_categorical(df[c], vocabs[c])

    vocab_sizes = {c: len(v) for c, v in vocabs.items()}
    print(f"Categorical vocabulary sizes: {vocab_sizes}")

    # --- split each region into bank-training rows + validation rows ---
    per_region_val = GLOBAL_VAL_SIZE // len(REGION_MAP)

    client_frames = {}
    val_frames = []
    for region in REGION_MAP.keys():
        region_df = df[df["region"] == region].drop(columns=["region"]).reset_index(drop=True)
        region_df = region_df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
        val_part = region_df.iloc[:per_region_val]
        client_part = region_df.iloc[per_region_val:]
        val_frames.append(val_part)
        client_frames[region] = client_part.reset_index(drop=True)

    global_val_df = pd.concat(val_frames, ignore_index=True)

    # --- global numeric scaler, fit across ALL banks combined (critical fix, see deep-dive doc Section 7 bug #6) ---
    all_client_df = pd.concat(list(client_frames.values()), ignore_index=True)
    mean = all_client_df[numeric_cols].mean().values
    std = all_client_df[numeric_cols].std().values
    std = np.where((std == 0) | np.isnan(std), 1.0, std)
    mean = np.where(np.isnan(mean), 0.0, mean)

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "global_scaler.json"), "w") as f:
        json.dump({"numeric_columns": numeric_cols, "mean": mean.tolist(), "scale": std.tolist()}, f)

    with open(os.path.join(DATA_DIR, "categorical_vocabs.json"), "w") as f:
        json.dump({"columns": present_cat_cols, "vocabs": vocabs, "vocab_sizes": vocab_sizes}, f)

    # --- save per-bank shards + global validation set ---
    summary = {}
    for bank_name, region in zip(BANK_NAMES, REGION_MAP.keys()):
        client_df = client_frames[region]
        out_path = os.path.join(DATA_DIR, f"{bank_name}.csv")
        client_df.to_csv(out_path, index=False)
        balance = client_df["target"].value_counts(normalize=True).to_dict()
        summary[bank_name] = {"n_samples": len(client_df), "target_balance": {str(k): v for k, v in balance.items()}}
        print(f"  {bank_name} ({region}): {len(client_df)} samples, target balance = {balance}")

    global_val_df.to_csv(os.path.join(DATA_DIR, "server_validation.csv"), index=False)
    print(f"  Server global validation set: {len(global_val_df)} samples")

    with open(os.path.join(DATA_DIR, "client_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(DATA_DIR, "feature_meta.json"), "w") as f:
        json.dump({"numeric_columns": numeric_cols, "categorical_columns": present_cat_cols}, f, indent=2)

    print(f"\nDone. All files written to {DATA_DIR}")


if __name__ == "__main__":
    main()
