"""Reproduction of the ranking calculation shown in Noronha et al. (2026), Fig. 7.

The article's Fig. 7 normalizes each criterion column by its column sum,
multiplies by the published criterion weights, sums each alternative's
weighted values, and ranks alternatives in descending order.
"""
from __future__ import annotations

import numpy as np


def normalize_columns_by_sum(scores) -> np.ndarray:
    """Normalize a positive decision matrix column-wise: r_ij = x_ij / sum_i(x_ij)."""
    x = np.asarray(scores, dtype=float)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("The decision matrix must be a non-empty 2D array.")
    if not np.isfinite(x).all():
        raise ValueError("The decision matrix must contain only finite values.")
    if np.any(x < 0):
        raise ValueError("Scores must be non-negative.")
    column_sums = x.sum(axis=0)
    if np.any(column_sums <= 0):
        raise ValueError("Every criterion column must have a strictly positive sum.")
    return x / column_sums


def weighted_sum_ranking(scores, weights, top_k: int = 3) -> dict:
    """Apply the paper's column-sum normalization and weighted-sum ranking.

    Args:
        scores: matrix with shape (number_of_countermeasures, number_of_criteria).
        weights: normalized criterion weights in the same column order.
        top_k: number of alternatives to return in the recommendation list.

    Returns:
        normalized_scores, weighted_scores, final_scores, rank (1 = best),
        ordered_indices, top_indices.
    """
    x = np.asarray(scores, dtype=float)
    w = np.asarray(weights, dtype=float)

    if x.ndim != 2:
        raise ValueError("scores must be a 2D matrix.")
    if w.ndim != 1 or w.size != x.shape[1]:
        raise ValueError("weights length must match the number of criteria.")
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("weights must be finite and non-negative.")
    if not np.isclose(w.sum(), 1.0, atol=1e-6):
        raise ValueError("Published criterion weights must sum to 1.")
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    normalized = normalize_columns_by_sum(x)
    weighted = normalized * w
    final_scores = weighted.sum(axis=1)

    # Stable sorting makes ties deterministic. The article's Fig. 7 uses
    # ordinal ranking and argsort; this is the deterministic equivalent.
    ordered_indices = np.argsort(-final_scores, kind="stable")
    ranks = np.empty(len(final_scores), dtype=int)
    ranks[ordered_indices] = np.arange(1, len(final_scores) + 1)
    top_indices = ordered_indices[:min(top_k, len(ordered_indices))]

    return {
        "normalized_scores": normalized,
        "weighted_scores": weighted,
        "final_scores": final_scores,
        "rank": ranks,
        "ordered_indices": ordered_indices,
        "top_indices": top_indices,
    }
