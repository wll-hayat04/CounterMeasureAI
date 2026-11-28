"""Article-based MCDA and sensitivity analysis for CounterMeasureAI.
No fabricated scores, rankings or original expert comparisons.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
CRITERIA_IDS = [f'C{i}' for i in range(1, 6)]

# The order exactly follows the 19 rows of Table 4 in reference_results.json.
REFERENCE_TABLE4_IDS = [
    'CM16', 'CM19', 'CM03', 'CM07', 'CM05', 'CM12', 'CM10',
    'CM18', 'CM02', 'CM13', 'CM17', 'CM09', 'CM11', 'CM15',
    'CM01', 'CM08', 'CM06', 'CM14', 'CM04'
]


def read_json(filename):
    with (DATA / filename).open(encoding='utf-8') as f:
        return json.load(f)


def catalog():
    return pd.DataFrame(read_json('countermeasures.json')['countermeasures']).set_index('id')


def criteria():
    crit = pd.DataFrame(read_json('criteria.json')['criteria']).set_index('id')
    return crit.loc[CRITERIA_IDS]


def validate_scores(matrix):
    """Return validated 19x5 integer decision matrix, in publication ID order."""
    if not isinstance(matrix, pd.DataFrame):
        raise ValueError('Expected a DataFrame.')
    x = matrix.copy()
    if 'id' in x.columns:
        x = x.set_index('id')
    elif 'Countermeasure' in x.columns:
        x = x.set_index('Countermeasure')
    elif len(x.columns) and str(x.columns[0]).startswith('Unnamed'):
        x = x.set_index(x.columns[0])
    x.index = x.index.astype(str)
    ids = catalog().index.tolist()
    if len(x.index) != 19 or set(x.index) != set(ids) or x.index.duplicated().any():
        raise ValueError('Need exactly the 19 unique countermeasures CM01–CM19.')
    if not set(CRITERIA_IDS).issubset(set(x.columns)):
        raise ValueError('Missing one of C1, C2, C3, C4, C5 in the score matrix.')
    x = x.loc[ids, CRITERIA_IDS].apply(pd.to_numeric, errors='raise')
    if x.isna().any().any() or not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError('All 95 scores must be finite.')
    vals = x.to_numpy(dtype=float)
    if (vals < 1).any() or (vals > 10).any() or not (vals == np.round(vals)).all():
        raise ValueError('All scores must be integers between 1 and 10.')
    return x.astype(int)


def load_v1():
    """Prefer the user's original CSV; else use reconstruction of user-shared V1 scores."""
    folder = DATA / 'llm_evaluations'
    for name in [
        'SC01_llama3.1_8b.csv',
        'SC01_llama3_1_8b.csv',
        'SC01_v1_reconstructed_from_chat.csv',
    ]:
        path = folder / name
        if path.exists():
            try:
                return validate_scores(pd.read_csv(path)), path
            except (ValueError, KeyError):
                pass
    return None, None


def v2_status(prefix='SC01'):
    """Read saved version 2 outputs without creating or silently imputing missing scores."""
    folder = DATA / 'llm_evaluations'
    names = catalog().index
    valid, invalid = {}, {}
    for cm_id in names:
        f = folder / f'{prefix}_v2_{cm_id}.json'
        if not f.exists():
            continue
        try:
            with f.open(encoding='utf-8') as handle:
                obj = json.load(handle)
            payload = obj['scores_and_justifications']
            if set(payload) != set(CRITERIA_IDS):
                raise ValueError('Not exactly C1-C5.')
            for c in CRITERIA_IDS:
                val = payload[c]
                if type(val['score']) is not int or not 1 <= val['score'] <= 10:
                    raise ValueError(f'Invalid {c} score')
                if not isinstance(val['justification'], str) or not val['justification'].strip():
                    raise ValueError(f'Invalid {c} justification')
            valid[cm_id] = obj
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            invalid[cm_id] = str(exc)
    return valid, invalid


def matrix_from_v2(valid):
    if len(valid) != 19:
        raise ValueError(f'V2 incomplete: {len(valid)}/19 countermeasures.')
    data = {cm: [valid[cm]['scores_and_justifications'][c]['score'] for c in CRITERIA_IDS]
            for cm in catalog().index}
    return validate_scores(pd.DataFrame.from_dict(data, orient='index', columns=CRITERIA_IDS))


def evaluate_matrix(x, w=None):
    x = validate_scores(x)
    w = criteria()['weight'] if w is None else pd.Series(w, dtype=float).reindex(CRITERIA_IDS)
    if w.isna().any() or (w < 0).any() or not np.isclose(w.sum(), 1.0):
        raise ValueError('Weights must be nonnegative and sum to 1.')
    normalized = x.div(x.sum(axis=0), axis='columns')
    weighted = normalized.mul(w, axis='columns')
    scores = weighted.sum(axis=1)
    df = pd.DataFrame({
        'Global_Score': scores,
        'Rank': scores.rank(ascending=False, method='min').astype(int)
    })
    df = df.join(catalog()[['name']])
    return df.sort_values(['Global_Score', 'name'], ascending=[False, True]), normalized, weighted


def perturbed_weights(w, criterion_id, relative_change):
    new = w.copy().astype(float)
    old = float(w[criterion_id])
    if not 0 <= old < 1:
        raise ValueError('Expected a weight in [0, 1).')
    selected = old * (1 + relative_change)
    if not 0 <= selected <= 1:
        raise ValueError('Perturbed weight outside [0,1].')
    others = [c for c in w.index if c != criterion_id]
    new[criterion_id] = selected
    new.loc[others] *= (1 - selected) / (1 - old)
    return new


def sensitivity(x, variation=.06):
    x = validate_scores(x)
    w = criteria()['weight']
    ws = {'BASELINE': w.copy()}
    for c in CRITERIA_IDS:
        ws[f'{c}_PLUS_6'] = perturbed_weights(w, c, variation)
        ws[f'{c}_MINUS_6'] = perturbed_weights(w, c, -variation)
    ranks, values = {}, {}
    for label, weights in ws.items():
        ranking, _, _ = evaluate_matrix(x, weights)
        ranks[label] = ranking['Rank'].reindex(x.index)
        values[label] = ranking['Global_Score'].reindex(x.index)
    r = pd.DataFrame(ranks)
    s = pd.DataFrame(values)
    sd = r.std(axis=1, ddof=0)
    summary = pd.DataFrame({
        'Mean_Rank': r.mean(axis=1),
        'Rank_SD': sd,
        'Robustness_Index': 1 - sd / 8.98
    }).join(catalog()[['name']]).sort_values(['Mean_Rank', 'name'])
    return pd.DataFrame(ws).T, r, s, summary


def comparison_to_table4(summary):
    publication = read_json('reference_results.json')['published_mean_rank']
    ref = pd.DataFrame(publication)
    ref.index = REFERENCE_TABLE4_IDS
    assert len(ref) == 19
    comp = summary[['Mean_Rank', 'Rank_SD']].join(
        ref[['mean_rank', 'rank_standard_deviation']].rename(columns={
            'mean_rank': 'Published_Mean_Rank',
            'rank_standard_deviation': 'Published_Rank_SD'
        }), how='inner'
    )
    rho = float(comp['Mean_Rank'].corr(comp['Published_Mean_Rank'], method='spearman'))
    return comp.sort_values('Published_Mean_Rank'), rho


def diversity(x):
    x = validate_scores(x)
    tuples = x.apply(lambda row: tuple(row), axis=1)
    counts = tuples.value_counts()
    repeated = int(tuples.map(counts).gt(1).sum())
    return {'unique_vectors': int(counts.size), 'repeated_alternatives': repeated,
            'repetition_pct': 100 * repeated / len(x), 'distribution': counts}


def top_recommendations(ranking, n=3):
    """Return exactly n rows with deterministic tiebreak, but preserve their true tied ranks."""
    return ranking.head(n)


def export_sensitivity(x, prefix='SC01'):
    folder = DATA / 'sensitivity_analysis'
    folder.mkdir(parents=True, exist_ok=True)
    ws, r, scores, summary = sensitivity(x)
    for name, frame in [('weight_scenarios', ws), ('rank_matrix', r),
                        ('score_matrix', scores), ('robustness_results', summary)]:
        frame.to_csv(folder / f'{prefix}_{name}.csv', encoding='utf-8-sig')
    return folder
