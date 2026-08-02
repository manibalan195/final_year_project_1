# Federated Credit Risk Assessment — Base Papers 1 & 2 Only

A Federated Learning system for credit-risk prediction across simulated
banks, implementing:

- **Base Paper 1 — FedDSV**: dynamic participation + per-round Shapley Value
  contribution scoring (bank trust/security scoring).
- **Base Paper 2 — FedScFc**: global Z-score class rebalancing, data-subspace
  client clustering, and effective-number-of-samples weighted loss.

**Base Paper 3 has been removed from this version.** No edge-latency
benchmarking is included.

For the full technical deep-dive (equations, algorithms, every design
decision, every bug found and fixed, and exact dataset schema handling),
read **`PROJECT_DEEP_DIVE.md`** in this same folder. That file is written to
be self-contained — if you ever lose this chat, upload that file to a new
conversation and everything can pick up from there.

---

## 1. IMPORTANT — before you run anything

**Place your LendingClub `.feather` file inside the `raw_data/` folder.**
Any filename is fine as long as it ends in `.feather` — `data_prep.py`
auto-detects it.

```
final_project/
├── raw_data/
│   └── your_lendingclub_file.feather      <-- put your file here
├── data/                                   <-- auto-generated, do not touch
├── src/                                    <-- all the code
├── PROJECT_DEEP_DIVE.md
├── README.md                               <-- you are here
└── requirements.txt
```

## 2. Setup (one-time)

```bash
pip install -r requirements.txt
```

Everything runs on CPU — no GPU required.

## 3. Run the pipeline, IN THIS EXACT ORDER

```bash
cd src

python data_prep.py            # reads your feather file, cleans it, builds
                                 # 4 simulated banks + a global scaler +
                                 # categorical embedding vocabularies

python fl_server.py            # federated training: dynamic participation +
                                 # FedAvg + exact Shapley Value scoring
                                 # (Base Paper 1)

python zscore_rebalance.py     # Base Paper 2: global Z-score rebalancing demo

python clustering.py           # Base Paper 2: client subspace clustering demo

python malicious_experiment.py # Base Paper 1: flips 50% of one bank's labels,
                                 # confirms it's correctly ranked lowest-trust
```

**Read the printed output of `data_prep.py` carefully the first time** — it
prints a "COLUMN REPORT" telling you exactly which expected columns were
found or missing in your actual file. If your file's column names differ
even slightly from what's documented in `PROJECT_DEEP_DIVE.md` Section 5,
this report will tell you immediately instead of failing with a cryptic error
later.

Total run time on a normal laptop: a few minutes (the embedding-based model
is larger than a flat MLP, so `fl_server.py` and `malicious_experiment.py`
each take roughly 1–2 minutes — this is normal, not a hang).

## 4. Launch the dashboard

```bash
streamlit run app.py
```

Opens a browser tab (usually `http://localhost:8501`) with 6 tabs:
1. Dataset overview
2. Federated training curve + dynamic participation log + Shapley trust ranking
3. Z-score rebalancing before/after
4. Client clustering result
5. Malicious bank detection
6. A live prediction demo on a real loan record

To stop it, go back to the terminal and press `Ctrl+C`.

## 5. If something errors on your real data

The most likely failure point is `data_prep.py`, specifically if:
- `loan_status` or `addr_state` columns are missing or named differently in
  your file — these two are *required* (target and regional split source).
- Your file uses a different set of state-abbreviation values than expected.

Everything else in the leakage/categorical/numeric column lists is
**tolerant of being missing** — the pipeline will print a warning and
continue with whatever is actually present, rather than crashing.

If you hit an error you can't resolve, share the exact error message plus
the output of this one-liner (run from inside `src/`) and it can be
diagnosed precisely:

```bash
python3 -c "import pandas as pd, glob; df = pd.read_feather(glob.glob('../raw_data/*.feather')[0]); print(df.shape); print(list(df.columns))"
```

## 6. Model architecture (improved from earlier versions)

An **entity-embedding MLP**: categorical features (grade, sub_grade, purpose,
etc.) get learned embeddings instead of one-hot columns, concatenated with
scaled numeric features, then a deeper body (256 → 128 → 64 → 1) using
**LayerNorm** (not BatchNorm — BatchNorm's running statistics don't average
safely across non-IID clients under FedAvg; LayerNorm has no such issue).
Full reasoning in `PROJECT_DEEP_DIVE.md` Section 6.

## 7. Known simplifications (see PROJECT_DEEP_DIVE.md for full detail)

- Exact Shapley Value (not the SMC approximation) — fine at 4 banks, would
  need SMC to scale to many more clients.
- No homomorphic encryption on the Z-score rebalancing step (logic is
  faithful; the CKKS privacy layer is omitted).
- Contrastive feature loss (Base 2, Eq. 21) is not implemented — only the
  weighted cross-entropy piece (Eq. 19-20) is, which was the piece that
  actually mattered for making the model learn correctly.
- All random seeds are fixed (`GLOBAL_SEED = 42`) for reproducibility —
  results should be identical across repeated runs.
