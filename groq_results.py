"""Load a separately versioned 19-countermeasure Groq experiment.

Groq output is NEVER merged with historical Llama V1/V2 evaluations.
"""
from __future__ import annotations

import json
from pathlib import Path

from experiment import CRITERIA_IDS, DATA, catalog, validate_scores
from llm_engine import validate_response

GROQ_MODEL = 'openai/gpt-oss-20b'
FILENAME_PREFIX = 'SC01_groq_gpt_oss_20b_'


def filename_for(cm_id: str) -> Path:
    return DATA / 'llm_evaluations' / f'{FILENAME_PREFIX}{cm_id}.json'


def groq_status():
    """Return validated saved results and errors; never impute missing scores."""
    valid, invalid = {}, {}
    for cm_id in catalog().index:
        file = filename_for(cm_id)
        if not file.exists():
            continue
        try:
            with file.open(encoding='utf-8') as handle:
                obj = json.load(handle)
            if obj.get('countermeasure_id') != cm_id:
                raise ValueError('Incorrect countermeasure ID')
            if obj.get('provider') != 'groq' or obj.get('model') != GROQ_MODEL:
                raise ValueError('Incorrect evaluation provider or model')
            validate_response(obj['scores_and_justifications'])
            valid[cm_id] = obj
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            invalid[cm_id] = str(exc)
    return valid, invalid


def groq_matrix(valid):
    """Build the 19x5 matrix only when every result is validated."""
    if len(valid) != 19:
        raise ValueError(f'Groq experiment incomplete: {len(valid)}/19')
    import pandas as pd
    rows = {
        cm_id: [valid[cm_id]['scores_and_justifications'][criterion]['score']
                for criterion in CRITERIA_IDS]
        for cm_id in catalog().index
    }
    return validate_scores(pd.DataFrame.from_dict(rows, orient='index', columns=CRITERIA_IDS))
