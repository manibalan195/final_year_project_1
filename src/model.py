"""
model.py
--------
Entity-Embedding MLP for credit risk prediction.

Improvements over a plain flat MLP:
- Categorical features (grade, sub_grade, purpose, etc.) get learned
  embeddings instead of one-hot columns, so the model can learn real
  relationships between categories (e.g. sub_grades A1-A5 are more similar
  to each other than to G1-G5) instead of treating every category as
  equally unrelated.
- LayerNorm, NOT BatchNorm. BatchNorm keeps running mean/variance computed
  from whatever batch a client happens to see -- under non-IID data,
  different banks' BatchNorm statistics diverge and naively averaging them
  in FedAvg is a known failure mode (this is why FedBN-style research
  exists). LayerNorm normalizes across features within a single sample, not
  across a batch, and keeps no running statistics -- so it is safe to
  average directly under FedAvg, exactly like a plain Linear layer.
"""

import torch
import torch.nn as nn


def embedding_dim_for(cardinality: int) -> int:
    """Standard rule of thumb for embedding size."""
    return int(min(50, (cardinality + 1) // 2)) or 1


class CreditRiskEmbeddingMLP(nn.Module):
    def __init__(self, numeric_dim: int, cat_vocab_sizes: dict):
        """
        numeric_dim: number of numeric (scaled) input features
        cat_vocab_sizes: dict of {column_name: vocab_size} for each categorical column,
                         in a FIXED, consistent order (sorted by name) across every bank.
        """
        super().__init__()
        self.cat_columns = sorted(cat_vocab_sizes.keys())
        self.embeddings = nn.ModuleDict()
        total_embed_dim = 0
        for col in self.cat_columns:
            vocab_size = cat_vocab_sizes[col]
            dim = embedding_dim_for(vocab_size)
            self.embeddings[col] = nn.Embedding(vocab_size, dim)
            total_embed_dim += dim

        input_dim = numeric_dim + total_embed_dim

        self.body = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_numeric: torch.Tensor, x_categorical: dict):
        """
        x_numeric: (batch, numeric_dim) float tensor
        x_categorical: dict of {column_name: (batch,) long tensor of category indices}
        """
        embed_parts = [self.embeddings[col](x_categorical[col]) for col in self.cat_columns]
        if embed_parts:
            embed_concat = torch.cat(embed_parts, dim=1)
            full_input = torch.cat([x_numeric, embed_concat], dim=1)
        else:
            full_input = x_numeric
        return self.body(full_input)  # raw logits; use BCEWithLogitsLoss


def get_state_dict_copy(model: nn.Module):
    return {k: v.clone() for k, v in model.state_dict().items()}


def set_state_dict(model: nn.Module, state_dict):
    model.load_state_dict(state_dict)


def average_state_dicts(state_dicts: list, weights: list) -> dict:
    """Weighted average of a list of state_dicts (FedAvg aggregation)."""
    assert len(state_dicts) == len(weights)
    avg = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in state_dicts[0].items()}
    for sd, w in zip(state_dicts, weights):
        for k in avg:
            avg[k] += sd[k].float() * w
    return avg
