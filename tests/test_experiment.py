import numpy as np
import pandas as pd
import pytest
from experiment import (catalog, criteria, load_v1, evaluate_matrix, sensitivity,
                        diversity, comparison_to_table4, perturbed_weights, validate_scores)
from llm_engine import make_prompt, validate_response, scenario_sc01


def test_v1_load_and_scores():
    x, path = load_v1()
    assert x.shape == (19, 5)
    assert path is not None
    results, norm, weighted = evaluate_matrix(x)
    assert np.allclose(norm.sum(axis=0), 1)
    assert np.isclose(results['Global_Score'].sum(), 1)
    assert set(results.head(3).index) == {'CM13','CM16','CM19'}
    assert set(results.head(3)['Rank']) == {1}


def test_sensitivity_diversity_and_reference():
    x, _ = load_v1()
    weights, rank_matrix, score_matrix, robustness = sensitivity(x)
    assert weights.shape == (11, 5)
    assert rank_matrix.shape == (19, 11)
    assert np.allclose(weights.sum(axis=1), 1)
    assert np.isclose(robustness['Rank_SD'].mean(), 0)
    assert np.isclose(robustness['Robustness_Index'].mean(), 1)
    d = diversity(x)
    assert d['unique_vectors'] == 6
    assert d['repeated_alternatives'] == 17
    comp, rho = comparison_to_table4(robustness)
    assert comp.shape == (19, 4)
    assert np.isclose(rho, 0.1138, atol=.0001)


def test_reject_bad_scores():
    x, _ = load_v1()
    x.loc['CM01','C1'] = 11
    with pytest.raises(ValueError):
        validate_scores(x)


def test_valid_prompt_and_json_validation():
    cm = {'id':'CM16', 'name':catalog().loc['CM16','name']}
    prompt = make_prompt(scenario_sc01(), cm)
    assert 'The NHS sold out its staff' in prompt
    assert 'Promote fact-checking initiatives' in prompt
    result = {c:{'score':6,'justification':'Illustrative rationale'} for c in ['C1','C2','C3','C4','C5']}
    assert validate_response(result) == result
    result['C5']['score'] = 0
    with pytest.raises(ValueError):
        validate_response(result)
