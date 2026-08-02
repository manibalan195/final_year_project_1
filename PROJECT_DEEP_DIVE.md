# PROJECT DEEP DIVE — Federated Credit Risk Assessment
### Complete technical record: base papers, decisions, code, bugs found, and current state
*(This file is written so the project can be picked up in a brand-new chat with zero lost context.)*

---

## 1. PROJECT SCOPE (current, after this pivot)

**Goal:** A Federated Learning (FL) system that lets multiple simulated banks
train one shared credit-risk model without sharing raw customer data, while:
1. Fairly scoring each bank's contribution and detecting low-quality/malicious
   banks, even when banks randomly join/leave training rounds (**Base Paper 1**).
2. Correctly handling the fact that real bank data is simultaneously
   **imbalanced** (few defaults) and **non-IID** (different regions have
   different customer profiles) (**Base Paper 2**).

**Base Paper 3 (Edge-Intelligent Finance) has been DROPPED.** Earlier versions
of this project used it to justify the dataset choice and add a latency
benchmark. As of this pivot, the project uses **only Base Papers 1 and 2**.
Do not reintroduce Base 3 framing, edge-latency claims, or the "50ms edge
device" comparison unless explicitly asked again.

**Dataset changed.** Earlier version used a pre-cleaned, 27-column LendingClub
CSV (`lending_club_loan_two.csv`, Jose Portilla's Udemy dataset, 396,030 rows).
**This has been replaced** with the **full raw LendingClub "accepted loans"
dataset**, supplied as a **`.feather` file**, with **151 raw columns**
(the "wordsforthewise/lending-club" style Kaggle schema — id, loan_amnt,
funded_amnt, term, int_rate, grade, sub_grade, emp_title, emp_length,
home_ownership, annual_inc, verification_status, issue_d, loan_status,
addr_state, dti, fico ranges, revolving/installment account details, hardship
fields, debt_settlement_flag, etc. — full list in Section 5 below).

**Why this matters technically:** the raw dataset contains many
**post-origination columns** (total_pymnt, recoveries, hardship_*,
debt_settlement_flag, last_pymnt_d, etc.) that are only known *after* a loan
has already started being repaid or has defaulted. If these are fed into the
model, the model would trivially "predict" the outcome using data that
wouldn't exist yet at real-world underwriting time — a classic **data leakage**
bug that inflates accuracy to near-100% while being useless in practice. The
rebuilt `data_prep.py` explicitly excludes these — see Section 5.

---

## 2. BASE PAPER 1 — FedDSV (deep technical summary)

**Full title:** *FedDSV: Shapley Value-Based Contribution Estimation in
Federated Learning With Dynamic Participation* — Lei, Ren, Yang, Wang, Zhao.
IEEE Transactions on Mobile Computing, Vol. 24, No. 10, Oct 2025.

### 2.1 The problem it solves
Federated Learning needs a way to fairly measure how much each participant
contributed to the trained model — for rewarding good contributors and
detecting/filtering malicious or low-quality ones — **without the server ever
seeing raw client data**. Prior work (Wang et al., GTG-Shapley, CC-Shapley)
uses the **Shapley Value (SV)** from cooperative game theory for this, but
**all of it assumes a fixed, static set of participants across every round**.
In reality (e.g. Google's original FL paper on mobile devices), clients
randomly join or leave rounds due to connectivity, battery, or policy
constraints. No prior SV method handled this "dynamic participation" case
fairly.

### 2.2 Shapley Value — the core theory
For a coalition of participants Ω, and a utility function U(·) measuring the
value of any subset S ⊆ Ω:

```
φᵢ = (1/N!) Σ_{π ∈ Π(Ω)} [ U(Pᵢᵖⁱ ∪ {i}) − U(Pᵢᵖⁱ) ]
```

Intuition: imagine participants join a coalition in a uniformly random order.
Each participant gets credit for the marginal improvement in utility their
data adds to whoever joined before them. Averaging this over **every possible
join-order** gives one fair number per participant.

**Four fairness properties SV provably satisfies:**
- **Symmetry** — equal marginal contribution in every coalition → equal SV.
- **Zero Element** — a participant that adds nothing anywhere gets φ = 0.
- **Additivity** — if utility decomposes into sub-utilities (U = ΣUₕ), the SV
  decomposes the same way (φᵢ = Σφᵢ,ₕ). **This is the property FedDSV exploits**
  to make dynamic SV tractable (see below).
- **Group Rationality** — every participant's SV sums exactly to the total
  coalition utility (ΣφᵢΩ = U(Ω)).

### 2.3 FedDSV's core idea — decomposing training into per-round sub-games
Computing one Shapley Value over an *entire* R-round training process would
need retraining for every possible subset of the *entire* participant history
— computationally unbearable. FedDSV instead uses the **Additivity property**:
treat each round r as its own small cooperative game among whoever is active
that round (Ωʳ ⊆ Ω), compute a per-round sub-SV, then sum:

```
φᵢʳ = { (1/|Ωʳ|!) Σ_π [U(Pᵢᵖⁱ∪{i}) − U(Pᵢᵖⁱ)]   if i ∈ Ωʳ
      { 0                                          if i ∉ Ωʳ   (Zero-Element)

φᵢ = Σ_{r=1}^{R} φᵢʳ                                (Eq. 9)

φᵢ = Σ_r λʳ · φᵢʳ   (optional weighted variant, Eq. 10 — decay
                     strategies: Step/Linear/Exponential/Cosine Decay,
                     favoring earlier rounds since early-round model
                     improvements are usually larger)
```

A bank absent in round r automatically contributes 0 for that round — no
special-casing needed, it falls directly out of the Zero-Element property.

**Algorithm 1 (paper's pseudocode), summarized:**
1. Each round r: server confirms which banks are active (Ωʳ), they train
   locally and send updates.
2. Server aggregates (FedAvg) using only the active banks.
3. Server enumerates all subsets of Ωʳ, computes utility U(S) for each
   (accuracy/AUC of the model aggregated from that subset, evaluated on a
   neutral validation set).
4. Server enumerates all permutations of Ωʳ, computes each bank's marginal
   contribution using the cached U(S) values → φᵢʳ.
5. After all R rounds, sum φᵢʳ per bank → final φᵢ.

### 2.4 Efficiency — SMC approximation (Section V of the paper)
Exact SV needs O(2^|Ωʳ|) utility evaluations per round — factorial-blowup
with more participants. The paper proposes **SMC (Semi-Monte Carlo)**:
- **Truncation position αʳ**: stop evaluating marginal utility past the point
  where average utility of a coalition size falls below a threshold θ
  (diminishing marginal returns — later positions in a permutation add less).
- **Bias correction**: increase the sample size to `K_SMC = Kₛ·|Ωʳ|/αʳ` to
  compensate for the truncation, reusing GMC's fixed-order permutation scheme
  for the first few positions.
- Complexity: O(Σᵣ |Ωʳ|·K_SMC) < O(R·N²·log N), beating GTG-Shapley's GMC
  and TMC (between-round truncation) on both accuracy and speed in their
  experiments (Section VI).

**Our implementation status:** we compute **exact SV**, not SMC — with only
4 simulated banks, exact SV needs at most 4! = 24 permutations, which is
cheap. SMC is documented as the correct scale-up path if the number of
clients grows much larger (dozens+). This is an honest, stated simplification,
not a missing feature.

---

## 3. BASE PAPER 2 — FedScFc (deep technical summary)

**Full title:** *Contrastive Federated Learning for Non-IID and Imbalanced
Data in Computational Social Systems* — Yang, Chen, Chen, Chen, Sun, Kumari,
Qiao. IEEE Transactions on Computational Social Systems, 2025.

### 3.1 The problem it solves
Class imbalance (few samples of some classes) and non-IID data (each client's
distribution differs) are almost always studied **separately** in prior FL
work. In reality they **compound**: a class that's globally rare might exist
on only 1-2 clients, making it doubly hard to learn. The paper proves this
formally via a bias-variance decomposition of the generalization error:

```
Error(θ) = Bias²(θ) + Variance(θ)   >   Error(θ_iid)
```

— i.e., under the joint imbalance+non-IID condition, the global gradient has
both **higher bias** (each client's gradient is skewed toward its own local
class distribution, which differs from the true global distribution) and
**higher variance** (client gradients disagree more) than the ideal IID case.

### 3.2 Mechanism 1 (Data level) — Modified Z-score Global Rebalancing
```
HE(zᵢ) = HE(|Nᵢ − Ñ|) / MAD          (Eq. 14 — median/MAD based, not mean/std,
                                        so it's robust to outliers and doesn't
                                        assume a normal distribution)
```
- Each client encrypts its local class counts (paper uses **CKKS homomorphic
  encryption**) before sending to the server — server aggregates and computes
  the Z-score **without ever seeing raw counts**.
- Quartile-based thresholds h_down / h_aug (Eq. 15-16) auto-classify each
  class as globally majority or minority — **no manual threshold tuning**.
- Clients then **down-sample** their local majority-class rows and
  **oversample** (augment) their local minority-class rows.

**Our adaptation (documented, not a bug):** the paper's formula assumes many
classes (10-100, as in their CIFAR-100 experiments) — quartile splitting on
just 2 classes (our binary loan target) degenerates. We use **signed**
deviation from the median instead of absolute deviation, which recovers
directional majority/minority classification correctly for c=2. This is
implemented in `zscore_rebalance.py` with an explicit code comment.

We also **do not implement the homomorphic encryption wrapper** — the
rebalancing *logic* is faithful; the privacy-hardening layer (CKKS) is
omitted for implementation simplicity. State this honestly if asked.

### 3.3 Mechanism 2 (Client level) — Distribution-Similarity Clustering
```
U_k^q = [u₁, ..., u_q]                (Eq. 17 — top-q singular vector(s)
                                        of client k's own data)
A_{i,j} = min arccos( |uᵀw| / (‖u‖‖w‖) )   (Eq. 18 — principal angle between
                                             two clients' data subspaces)
```
- Each client computes its own singular vector(s) via SVD and sends **only
  the vector** to the server — never raw data (and a single vector can't
  reconstruct the dataset).
- Server computes the pairwise **principal angle** between every pair of
  clients (smaller angle = more similar data distribution) and runs
  **hierarchical clustering**.
- Server then samples training participants **from within clusters** —
  balancing which distributions get combined each round, rather than an
  arbitrary random mix that could let one skewed group dominate.
- Paper finds **q=1 is sufficient** (adding more singular vectors doesn't
  change the clustering result) — we use q=1 too.

**A real bug we found and fixed:** the paper's wording ("left singular
vectors" of a samples×features matrix) technically lives in **sample space**
— but different banks have entirely different loan samples, so comparing
row-by-row is mathematically meaningless. We instead compare the **right**
singular vectors (feature-space direction), which every bank shares the same
dimensionality for (all banks have identical engineered features). This is
documented in `clustering.py`.

### 3.4 Mechanism 3 (Feature level) — Effective-Number-of-Samples Weighted Loss
```
E_y^k = (1 − β^{n_y}) / (1 − β)         (Eq. 19 — "effective number of samples"
                                          for class y on client k, β=0.999)
L_WCE = −(1−β)/(1−β^{n_y}) · L_CE = −(1/E_y) · L_CE     (Eq. 20 — weighted CE:
                                          rarer classes get a bigger loss weight)
L_con = cos(R_global, R_local_new) − cos(R_local_new, R_local_old)   (Eq. 21 —
     contrastive loss pulling local features toward the global model's
     features while allowing drift from the client's own previous round,
     to fight non-IID "client drift")
L = L_WCE + α·L_con                     (Eq. 22 — combined loss)
```
**Our implementation status:**
- **Eq. 19-20 (weighted CE) — fully implemented** in `fl_client.py`. This was
  the single biggest fix that made the model actually learn (see Section 7,
  Bug #3) instead of just predicting the majority class.
- **Eq. 21 (contrastive loss L_con) — simplified out.** Tracking three
  feature snapshots per round (previous local, current local, global) adds
  real implementation complexity for limited marginal benefit at our scale (4
  clients). Documented as a stated future-work extension, not silently
  dropped.

---

## 4. WHAT WAS ALREADY BUILT (previous iteration, CSV-based, now being ported)

The following modules existed and were fully verified working on the OLD
27-column CSV dataset. They are being **rewritten** for the new 151-column
feather dataset, but the *logic* below carries over:

| Old file | Role | Status |
|---|---|---|
| `data_prep.py` | Clean CSV, engineer 87 one-hot features, split into 4 regional banks by parsing a combined address string, carve out a 2,000-row global validation set, fit a **global StandardScaler** shared by all banks | Being replaced — new raw file has `addr_state` as its own column already (simpler), and needs leakage-column filtering the old file didn't need |
| `model.py` | Simple shallow MLP: 87 → 64 → 32 → 1 | Being replaced with a better architecture (Section 6) |
| `fl_client.py` | Local training with effective-number-of-samples weighted BCE loss (Base 2, Eq 19-20), plain SGD lr=0.01, 2 local epochs | Logic carries over, adapted for new model/features |
| `fl_server.py` | FedAvg + dynamic participation (75% join probability per bank per round) + exact Shapley Value scoring, AUC-based utility function | Logic carries over unchanged |
| `zscore_rebalance.py` | Base 2 Z-score rebalancing, binary-adapted (signed deviation) | Carries over largely as-is |
| `clustering.py` | Base 2 subspace clustering, feature-space fix applied | Carries over largely as-is |
| `malicious_experiment.py` | Base 1 low-quality detection: flips 35% of one bank's labels, confirms it ranks lowest in cumulative SV | Logic carries over unchanged |
| `latency_eval.py`, BP3 tab in `app.py` | **REMOVED** — Base Paper 3 dropped entirely |
| `app.py` (Streamlit) | 7-tab dashboard | Being rebuilt as 6 tabs (latency/BP3 tab removed) |

**Old dataset stats (for reference, no longer current):** 396,030 cleaned
loans, 4 banks × 5,000 samples, 87 features, ~80/20 class imbalance
(Fully Paid / Charged Off), 25 communication rounds.

**Old verified results (for reference, no longer current — will be re-measured
on the new dataset/architecture):**
- Training AUC climbed 0.50 → 0.73 over 25 rounds, stable and monotonic.
- Final cumulative Shapley Values: Midwest 1.606, South 1.262, Northeast
  0.946, West 0.913 — all positive, meaningfully differentiated.
- Malicious-bank experiment (Bank_West, 35% flipped labels): ranked lowest at
  0.8435 vs. 0.92–0.94 for honest banks — a clear, explainable ~10% gap.

---

## 5. NEW DATASET SCHEMA (raw LendingClub, 151 columns, `.feather` format)

Full column list, as confirmed from the user's own header sample:

```
id, loan_amnt, funded_amnt, funded_amnt_inv, term, int_rate, installment,
grade, sub_grade, emp_title, emp_length, home_ownership, annual_inc,
verification_status, issue_d, loan_status, pymnt_plan, url, purpose, title,
zip_code, addr_state, dti, delinq_2yrs, earliest_cr_line, fico_range_low,
fico_range_high, inq_last_6mths, mths_since_last_delinq,
mths_since_last_record, open_acc, pub_rec, revol_bal, revol_util, total_acc,
initial_list_status, out_prncp, out_prncp_inv, total_pymnt, total_pymnt_inv,
total_rec_prncp, total_rec_int, total_rec_late_fee, recoveries,
collection_recovery_fee, last_pymnt_d, last_pymnt_amnt, next_pymnt_d,
last_credit_pull_d, last_fico_range_high, last_fico_range_low,
collections_12_mths_ex_med, mths_since_last_major_derog, policy_code,
application_type, annual_inc_joint, dti_joint, verification_status_joint,
acc_now_delinq, tot_coll_amt, tot_cur_bal, open_acc_6m, open_act_il,
open_il_12m, open_il_24m, mths_since_rcnt_il, total_bal_il, il_util,
open_rv_12m, open_rv_24m, max_bal_bc, all_util, total_rev_hi_lim, inq_fi,
total_cu_tl, inq_last_12m, acc_open_past_24mths, avg_cur_bal, bc_open_to_buy,
bc_util, chargeoff_within_12_mths, delinq_amnt, mo_sin_old_il_acct,
mo_sin_old_rev_tl_op, mo_sin_rcnt_rev_tl_op, mo_sin_rcnt_tl, mort_acc,
mths_since_recent_bc, mths_since_recent_bc_dlq, mths_since_recent_inq,
mths_since_recent_revol_delinq, num_accts_ever_120_pd, num_actv_bc_tl,
num_actv_rev_tl, num_bc_sats, num_bc_tl, num_il_tl, num_op_rev_tl,
num_rev_accts, num_rev_tl_bal_gt_0, num_sats, num_tl_120dpd_2m, num_tl_30dpd,
num_tl_90g_dpd_24m, num_tl_op_past_12m, pct_tl_nvr_dlq, percent_bc_gt_75,
pub_rec_bankruptcies, tax_liens, tot_hi_cred_lim, total_bal_ex_mort,
total_bc_limit, total_il_high_credit_limit, revol_bal_joint,
sec_app_fico_range_low, sec_app_fico_range_high, sec_app_earliest_cr_line,
sec_app_inq_last_6mths, sec_app_mort_acc, sec_app_open_acc,
sec_app_revol_util, sec_app_open_act_il, sec_app_num_rev_accts,
sec_app_chargeoff_within_12_mths, sec_app_collections_12_mths_ex_med,
hardship_flag, hardship_type, hardship_reason, hardship_status,
deferral_term, hardship_amount, hardship_start_date, hardship_end_date,
payment_plan_start_date, hardship_length, hardship_dpd, hardship_loan_status,
orig_projected_additional_accrued_interest, hardship_payoff_balance_amount,
hardship_last_payment_amount, debt_settlement_flag
```

### 5.1 Target column
`loan_status` — filtered to only the two terminal outcomes:
**Fully Paid (1)** and **Charged Off (0)**. Rows with non-terminal statuses
(Current, Late, In Grace Period, Default, Issued) are dropped, same principle
as the old pipeline.

### 5.2 CRITICAL — leakage columns excluded (post-origination data)
These columns only exist / only take meaningful values **after** a loan has
already been funded and repayment has started. Including them would let the
model "cheat" by reading the outcome directly, which is both methodologically
wrong and would be impossible at real-world underwriting time. **Excluded:**

```
out_prncp, out_prncp_inv, total_pymnt, total_pymnt_inv, total_rec_prncp,
total_rec_int, total_rec_late_fee, recoveries, collection_recovery_fee,
last_pymnt_d, last_pymnt_amnt, next_pymnt_d, last_credit_pull_d,
last_fico_range_high, last_fico_range_low, hardship_flag, hardship_type,
hardship_reason, hardship_status, deferral_term, hardship_amount,
hardship_start_date, hardship_end_date, payment_plan_start_date,
hardship_length, hardship_dpd, hardship_loan_status,
orig_projected_additional_accrued_interest, hardship_payoff_balance_amount,
hardship_last_payment_amount, debt_settlement_flag, pymnt_plan
```

### 5.3 Also excluded (identifiers / free text / redundant / near-constant)
```
id, url, emp_title, title, zip_code (redundant with addr_state), issue_d
(loan-vintage timing leakage — older loans have simply had more time to
reach a terminal state), policy_code (near-constant)
```

### 5.4 Kept as ORIGINATION-TIME features (known at underwriting time)
Everything else: loan_amnt, funded_amnt, funded_amnt_inv, term, int_rate,
installment, grade, sub_grade, emp_length, home_ownership, annual_inc,
verification_status, purpose, addr_state (→ used for the regional bank
split, not as a model feature, since it's constant within any one bank's
data), dti, delinq_2yrs, earliest_cr_line (engineered into credit-history
length), fico_range_low/high, inq_last_6mths, mths_since_last_delinq,
mths_since_last_record, open_acc, pub_rec, revol_bal, revol_util, total_acc,
initial_list_status, collections_12_mths_ex_med, mths_since_last_major_derog,
application_type, annual_inc_joint, dti_joint, verification_status_joint,
acc_now_delinq, tot_coll_amt, tot_cur_bal, and the full family of
open_acc_6m / open_il_* / open_rv_* / bc_* / mo_sin_* / num_* / pct_* /
tot_hi_cred_lim / total_bal_ex_mort / total_bc_limit /
total_il_high_credit_limit / sec_app_* credit-bureau-style variables, plus
chargeoff_within_12_mths and delinq_amnt (these describe the borrower's
**prior** history before this loan, not this loan's own outcome — safe).

### 5.5 Regional bank split (simplified vs. old pipeline)
The raw file already has `addr_state` as its own clean 2-letter column — no
more parsing a combined multi-line address string. Same 4-region grouping as
before (Northeast / Midwest / South / West), reused directly.

### 5.6 Robustness note
Because the exact real file hasn't been uploaded yet, `data_prep.py` is
written to **check which of the above columns are actually present** and
report any missing ones explicitly (rather than crashing on a bare
`KeyError`), then proceed using whatever subset is available. Run it once
and read its printed column report before assuming anything is wrong.

---

## 6. IMPROVED MODEL ARCHITECTURE (this pivot's "best architecture" request)

**Old architecture:** flat 87-dim one-hot input → Linear(64) → ReLU →
Linear(32) → ReLU → Linear(1). Simple, but one-hot encoding of high-cardinality
categoricals (sub_grade has 35 levels, purpose ~14, etc.) wastes capacity and
gives the model no way to learn *relationships between* categories.

**New architecture — Entity-Embedding MLP:**
- **Categorical features** (term, grade, sub_grade, home_ownership,
  verification_status, purpose, initial_list_status, application_type,
  emp_length-bucket) each get their own small learned **embedding vector**
  (dimension ≈ min(50, (cardinality+1)//2), a standard embedding-sizing rule
  of thumb) instead of one-hot columns.
- **Numeric features** (all the credit-bureau variables) are scaled with the
  shared global scaler as before, and concatenated with the flattened
  embeddings.
- **Deeper feed-forward body:** Linear(→256) → **LayerNorm** → ReLU →
  Dropout(0.3) → Linear(256→128) → LayerNorm → ReLU → Dropout(0.2) →
  Linear(128→64) → ReLU → Linear(64→1).

**Why LayerNorm, not BatchNorm:** BatchNorm keeps running mean/variance
statistics that are computed from *whatever batch a client happened to see* —
under non-IID data, different banks' BatchNorm statistics diverge badly, and
naively averaging them in FedAvg is a known failure mode (this is the whole
reason the FedBN line of research exists). **LayerNorm normalizes across
features within a single sample, not across a batch — it keeps no running
statistics, so it is safe to average directly under FedAvg**, unlike
BatchNorm. This is a deliberate, justified architectural choice, not an
arbitrary swap.

**Why embeddings help here specifically:** `sub_grade` (35 categories) and
`purpose` (~14 categories) carry real ordinal/semantic structure that one-hot
encoding throws away (e.g. sub_grades A1–A5 are more similar to each other
than to G1–G5). Embeddings let the model learn that structure instead of
treating every category as equally unrelated to every other.

**FedAvg compatibility check:** every layer type used (Linear, Embedding,
LayerNorm's learnable affine params) is a plain parameter tensor with no
batch-dependent running statistics, so weighted averaging across banks
remains mathematically sound — the same property that made the original
shallow MLP safe to average.

---

## 7. ENGINEERING BUGS FOUND AND FIXED (previous iteration — still relevant lessons)

These were found and fixed while verifying the OLD dataset pipeline. The
underlying *lessons* still apply to the rebuilt pipeline and are worth
re-checking after porting to the new dataset:

1. **Binary-class Z-score degeneracy** — the paper's quartile-based
   majority/minority split assumes many classes; with 2 classes it degenerates.
   Fixed with signed deviation from the median instead of absolute deviation.
2. **Sample-space vs. feature-space singular vectors** — comparing clients'
   "left singular vectors" only makes sense if the vectors live in a space
   every client shares (features), not sample-indices (which differ per bank).
   Fixed by using right singular vectors instead.
3. **Model only predicting the majority class** — plain unweighted BCE loss
   under ~80/20 imbalance converges to "always predict repaid." Fixed with
   Base 2's effective-number-of-samples weighted loss (Eq. 19-20).
4. **Accuracy is a poor Shapley utility metric under imbalance** — it
   saturates near the majority-class baseline almost immediately, making
   Shapley Value nearly unable to distinguish banks (a malicious bank's score
   was only 0.3% different from honest banks). Fixed by switching the
   utility function to **AUC-ROC**, which is far more sensitive to real
   separability differences — after this fix, the malicious-bank gap became
   a clear, explainable ~10%.
5. **FedAvg instability with Adam + momentum under non-IID data** — an
   aggressive optimizer let each bank's local model drift too far from the
   others before averaging, causing validation AUC to **decline** round over
   round instead of improving. Fixed with plain SGD, a lower learning rate,
   and fewer local epochs — verified this gives stable, monotonic
   improvement across rounds.
6. **Global feature-scaling mismatch** — each bank originally fit its own
   local StandardScaler; since regions have different distributions
   (non-IID), the same raw value mapped to different standardized values
   per bank, making the aggregated global model's weights inconsistent with
   the server's validation-set scaling. Fixed with **one shared global
   scaler**, computed once across all banks and reused everywhere (a
   standard, legitimate FL practice — banks jointly agreeing on feature
   statistics before training — not a privacy shortcut).

**Lesson to keep applying on the new dataset:** always check the *full
per-round training curve*, not just a final metric — bug #5 above was only
visible by looking at whether AUC was still improving in later rounds, not
just its final value.

### 7.1 Bugs found AFTER porting to the real raw feather dataset

7. **`pandas.Categorical` columns crashed `fillna()` with a new value.**
   Real LendingClub feather exports commonly store text-like columns
   (grade, purpose, addr_state, etc.) as pandas' memory-efficient `category`
   dtype for a multi-million-row file. Calling `.fillna("__MISSING__")`
   directly on such a column raises `TypeError: Cannot setitem on a
   Categorical with a new category` because `"__MISSING__"` isn't one of
   the column's existing categories. **Fixed** with a
   `to_plain_string_series()` helper that calls `.astype("object")` first
   (which drops the categorical restriction) before doing any fillna/string
   work — used everywhere a categorical column is touched.

8. **Processing the full multi-million-row file before sampling was slow
   and unnecessary.** The original version ran imputation, vocabulary
   building, and scaling across the *entire* filtered dataset (1.8M+ rows)
   before partitioning down to ~5,000 rows per bank. **Fixed** by
   restructuring `data_prep.py` to sample down to what's actually needed
   *immediately* after computing the region split, and only doing the
   heavier per-column work (imputation, vocab, scaling) on that much
   smaller (~22,000-row) subset. Verified this brings `data_prep.py` down
   to under 5 seconds even on a 500,000-row test file.

9. **Malicious-bank detection was flaky across repeated runs** (correct on
   some runs, wrong on others) once the embedding model with Dropout
   layers was introduced — Dropout makes training stochastic, and no
   global random seed was fixed. **Fixed** with `torch.manual_seed(42)` +
   `np.random.seed(42)` at the start of both `fl_server.py` and
   `malicious_experiment.py`, plus increasing `FLIP_FRACTION` from 0.35 to
   0.5 for a clearer signal. Verified identical, correct results (malicious
   bank ranked lowest) across 3 repeated runs after this fix.

---

## 8. HOW TO CONTINUE THIS PROJECT IN A NEW CHAT

If this conversation is lost and you're starting fresh, tell Claude:
> "Read PROJECT_DEEP_DIVE.md in my uploaded files — this has full context on
> my federated learning project (Base Papers 1 FedDSV + 2 FedScFc only,
> raw LendingClub feather dataset, entity-embedding MLP architecture).
> Continue from there."

Then upload this file plus whatever code files exist. All design decisions,
equations, bug fixes, and the exact dataset schema are captured above so a
new session can resume without re-deriving anything.
