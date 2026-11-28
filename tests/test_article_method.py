import numpy as np
import pytest

from mcdm.article_method import normalize_columns_by_sum, weighted_sum_ranking


def test_column_sum_normalization():
    x = np.array([[8.0, 6.0], [4.0, 9.0]])
    result = normalize_columns_by_sum(x)
    expected = np.array([[8 / 12, 6 / 15], [4 / 12, 9 / 15]])
    assert np.allclose(result, expected)
    assert np.allclose(result.sum(axis=0), [1.0, 1.0])


def test_weighted_sum_ranking():
    x = np.array([[8.0, 6.0], [4.0, 9.0]])
    result = weighted_sum_ranking(x, [0.6, 0.4], top_k=2)
    assert np.allclose(result["final_scores"], [0.56, 0.44])
    assert result["rank"].tolist() == [1, 2]
    assert result["top_indices"].tolist() == [0, 1]


def test_rejects_weights_not_summing_to_one():
    with pytest.raises(ValueError):
        weighted_sum_ranking([[1, 2], [2, 1]], [0.2, 0.2])


def test_rejects_zero_sum_column():
    with pytest.raises(ValueError):
        normalize_columns_by_sum([[1, 0], [2, 0]])
