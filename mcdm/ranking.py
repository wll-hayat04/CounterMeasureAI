
import numpy as np
import pandas as pd


def normalize_by_column(matrix):
    """
    Normalize each criterion column by its column sum.
    """

    if not isinstance(matrix, pd.DataFrame):
        raise TypeError("Matrix must be a Pandas DataFrame.")

    if matrix.empty:
        raise ValueError("Decision matrix is empty.")

    matrix = matrix.astype(float)

    if matrix.isna().any().any():
        raise ValueError("Decision matrix contains missing values.")

    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("Matrix contains non-finite values.")

    if (matrix < 0).any().any():
        raise ValueError("Scores must be non-negative.")

    column_sums = matrix.sum(axis=0)

    if (column_sums <= 0).any():
        raise ValueError("Every criterion must have a positive sum.")

    return matrix.div(column_sums, axis=1)


def calculate_weighted_matrix(normalized_matrix, weights):
    """
    Multiply normalized scores by criterion weights.
    """

    weights = pd.Series(weights, dtype=float)

    if set(normalized_matrix.columns) != set(weights.index):
        raise ValueError("Criteria and weights do not match.")

    weights = weights.reindex(normalized_matrix.columns)

    if not np.isfinite(weights.to_numpy()).all():
        raise ValueError("Weights must be finite.")

    if (weights < 0).any():
        raise ValueError("Weights must be non-negative.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Weights must sum to 1.")

    return normalized_matrix.mul(weights, axis=1)


def rank_countermeasures(matrix, weights):
    """
    Execute the article's column-normalization
    and weighted aggregation procedure.
    """

    normalized = normalize_by_column(matrix)

    weighted = calculate_weighted_matrix(
        normalized,
        weights
    )

    global_scores = weighted.sum(axis=1)

    ranking = pd.DataFrame({
        "Global_Score": global_scores,
        "Rank": global_scores.rank(
            ascending=False,
            method="min"
        ).astype(int)
    })

    ranking = ranking.sort_values(
        ["Global_Score"],
        ascending=False,
        kind="stable"
    )

    return normalized, weighted, ranking
