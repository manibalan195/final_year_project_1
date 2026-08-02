"""
app.py
------
Streamlit dashboard for the Federated Credit Risk Assessment project.
Base Paper 1 (FedDSV) + Base Paper 2 (FedScFc) only -- no Base Paper 3.

Run with:  streamlit run app.py
"""

import json
import os
import numpy as np
import pandas as pd
import streamlit as st
import torch

from config import DATA_DIR, BANK_NAMES
from model import CreditRiskEmbeddingMLP
from fl_client import load_global_scaler, load_categorical_meta

st.set_page_config(page_title="Federated Credit Risk Assessment", layout="wide")
st.title("🏦 Federated Credit Risk Assessment")
st.caption("Base Paper 1: FedDSV (dynamic Shapley contribution)  |  "
           "Base Paper 2: FedScFc (Z-score rebalancing + clustering + weighted loss)")


def load_json(name):
    path = f"{DATA_DIR}/{name}"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


tabs = st.tabs([
    "1. Dataset Overview",
    "2. Federated Training & Shapley Scoring",
    "3. Z-score Rebalancing (Base 2)",
    "4. Client Clustering (Base 2)",
    "5. Malicious Bank Detection (Base 1)",
    "6. Try a Prediction",
])

# ---------------------------------------------------------------- TAB 1
with tabs[0]:
    st.header("Simulated Bank Clients")
    summary = load_json("client_summary.json")
    if summary is None:
        st.warning("Run `data_prep.py` first.")
    else:
        rows = []
        for bank, info in summary.items():
            bal = info["target_balance"]
            rows.append({
                "Bank": bank,
                "# Samples": info["n_samples"],
                "% Repaid (majority)": f"{bal.get('1', 0)*100:.1f}%",
                "% Defaulted (minority)": f"{bal.get('0', 0)*100:.1f}%",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        meta = load_json("feature_meta.json")
        if meta:
            st.info(f"{len(meta['numeric_columns'])} numeric features + "
                     f"{len(meta['categorical_columns'])} embedded categorical features per bank. "
                     "Each bank only holds loans from its own US region — realistic non-IID data.")

# ---------------------------------------------------------------- TAB 2
with tabs[1]:
    st.header("Federated Training with Dynamic Participation + Shapley Scoring")
    history = load_json("training_history.json")
    if history is None:
        st.warning("Run `fl_server.py` first.")
    else:
        df_hist = pd.DataFrame(history)
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Global Validation Metrics per Round")
            metric_choice = st.radio("Metric", ["AUC (used for Shapley)", "Accuracy"], horizontal=True)
            col_name = "global_val_auc" if metric_choice.startswith("AUC") else "global_val_accuracy"
            st.line_chart(df_hist.set_index("round")[col_name])

        with col2:
            st.subheader("Which Banks Participated Each Round")
            participation = pd.DataFrame({
                "round": df_hist["round"],
                **{bank: df_hist["active_banks"].apply(lambda x: bank in x).astype(int) for bank in BANK_NAMES}
            }).set_index("round")
            st.dataframe(participation, use_container_width=True)
            st.caption("1 = bank was active that round, 0 = absent (dynamic participation, FedDSV Section IV-A).")

        st.subheader("Final Cumulative Shapley Value (Bank Trust Ranking)")
        final_sv = df_hist.iloc[-1]["cumulative_shapley"]
        sv_df = pd.DataFrame(list(final_sv.items()), columns=["Bank", "Cumulative Shapley Value"])
        sv_df = sv_df.sort_values("Cumulative Shapley Value", ascending=False)
        st.bar_chart(sv_df.set_index("Bank"))
        st.dataframe(sv_df, use_container_width=True)

# ---------------------------------------------------------------- TAB 3
with tabs[2]:
    st.header("Global Modified Z-score Rebalancing")
    rebal = load_json("rebalance_summary.json")
    if rebal is None:
        st.warning("Run `zscore_rebalance.py` first.")
    else:
        for bank, info in rebal.items():
            st.subheader(bank)
            c1, c2, c3 = st.columns(3)
            c1.metric("Samples before", info["n_before"])
            c2.metric("Samples after", info["n_after"])
            before_minor = info["before"].get("0", 0) * 100
            after_minor = info["after"].get("0", 0) * 100
            c3.metric("Minority class %", f"{after_minor:.1f}%", f"{after_minor-before_minor:+.1f} pts")

# ---------------------------------------------------------------- TAB 4
with tabs[3]:
    st.header("Client Clustering by Data-Subspace Similarity")
    cluster_result = load_json("clustering_result.json")
    if cluster_result is None:
        st.warning("Run `clustering.py` first.")
    else:
        angle_df = pd.DataFrame(cluster_result["angle_matrix"],
                                 index=cluster_result["bank_names"], columns=cluster_result["bank_names"])
        st.subheader("Pairwise Principal Angle (radians, smaller = more similar)")
        st.dataframe(angle_df.round(3), use_container_width=True)
        st.subheader("Resulting Clusters")
        for label, members in cluster_result["clusters"].items():
            st.write(f"**Cluster {label}:** {', '.join(members)}")

# ---------------------------------------------------------------- TAB 5
with tabs[4]:
    st.header("Low-Quality / Malicious Bank Detection")
    mal = load_json("malicious_experiment_result.json")
    if mal is None:
        st.warning("Run `malicious_experiment.py` first.")
    else:
        st.write(f"**Simulated attack:** `{mal['malicious_bank']}` had "
                 f"{mal['flip_fraction']*100:.0f}% of its training labels flipped.")
        ranking_df = pd.DataFrame(mal["final_ranking"], columns=["Bank", "Cumulative Shapley Value"])
        ranking_df["Status"] = ranking_df["Bank"].apply(
            lambda b: "🚩 MALICIOUS" if b == mal["malicious_bank"] else "✅ Honest")
        st.dataframe(ranking_df, use_container_width=True)
        st.bar_chart(ranking_df.set_index("Bank")["Cumulative Shapley Value"])

        malicious_rank = ranking_df.reset_index().index[ranking_df["Bank"] == mal["malicious_bank"]][0] + 1
        if malicious_rank == len(ranking_df):
            st.success(f"✅ Malicious bank correctly ranked LOWEST ({malicious_rank} of {len(ranking_df)}).")
        else:
            st.warning(f"Malicious bank ranked {malicious_rank} of {len(ranking_df)} this run.")

# ---------------------------------------------------------------- TAB 6
with tabs[5]:
    st.header("Try a Live Prediction")
    model_meta = load_json("model_meta.json")
    if model_meta is None or not os.path.exists(f"{DATA_DIR}/final_global_model.pt"):
        st.warning("Run `fl_server.py` first to produce a trained global model.")
    else:
        numeric_cols, mean, scale = load_global_scaler()
        cat_cols, vocab_sizes = load_categorical_meta()
        cat_cols = sorted(cat_cols)

        model = CreditRiskEmbeddingMLP(model_meta["numeric_dim"], model_meta["vocab_sizes"])
        model.load_state_dict(torch.load(f"{DATA_DIR}/final_global_model.pt"))
        model.eval()

        all_dfs = [pd.read_csv(f"{DATA_DIR}/{b}.csv") for b in BANK_NAMES]
        combined = pd.concat(all_dfs, ignore_index=True)

        st.write("Pick a real loan record from the dataset and see the model's prediction:")
        idx = st.slider("Sample index", 0, len(combined) - 1, 0)
        row = combined.iloc[idx]
        true_label = "Fully Paid ✅" if row["target"] == 1 else "Charged Off ⚠️"
        st.write(f"**True outcome:** {true_label}")
        with st.expander("Show raw feature values for this loan"):
            st.dataframe(row.to_frame().T, use_container_width=True)

        x_num = ((row[numeric_cols].values.astype(float) - mean) / scale).reshape(1, -1)
        x_num_t = torch.tensor(x_num, dtype=torch.float32)
        x_cat_t = {c: torch.tensor([int(row[c])], dtype=torch.long) for c in cat_cols}

        with torch.no_grad():
            logit = model(x_num_t, x_cat_t)
            prob = torch.sigmoid(logit).item()

        pred_label = "Fully Paid (predicted)" if prob > 0.5 else "Charged Off (predicted)"
        st.metric("Model's predicted probability of repayment", f"{prob*100:.1f}%")
        st.write(f"**Predicted decision:** {pred_label}")
