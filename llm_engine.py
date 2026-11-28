"""Resumable, locally hosted Llama evaluation with transparent criterion justifications."""
from __future__ import annotations

import json
from pathlib import Path

from experiment import CRITERIA_IDS, DATA, catalog, read_json, v2_status

MODEL = 'llama3.1:8b'


def scenario_sc01():
    return read_json('scenarios.json')['scenarios'][0]


def make_prompt(case, countermeasure):
    return f"""You are an expert in multi-criteria decision analysis.

Evaluate the following countermeasure in the context
of a potentially misleading news publication.

CASE:
{json.dumps(case, indent=2)}

COUNTERMEASURE:
{countermeasure['name']}

CRITERIA:
C1: Media Trust Index
C2: Media Literacy Index
C3: Consensus amongst fact-checkers
C4: Social and economic stability
C5: Resources of the police

INSTRUCTIONS:
1. Evaluate each criterion independently.
2. Assign an integer score from 1 to 10.
3. Provide a specific justification for each score.
4. Consider the countermeasure's actual characteristics.
5. Do not assume the publication is false without evidence.
6. Do not invent facts or evidence.
7. For C5, a high score means good feasibility
   given available police resources.
8. Do not force scores to be different.

Return only valid JSON in this format:

{{
  "C1": {{"score": 8, "justification": "..."}},
  "C2": {{"score": 7, "justification": "..."}},
  "C3": {{"score": 9, "justification": "..."}},
  "C4": {{"score": 6, "justification": "..."}},
  "C5": {{"score": 8, "justification": "..."}}
}}
"""


def validate_response(obj):
    if not isinstance(obj, dict) or set(obj) != set(CRITERIA_IDS):
        raise ValueError('Expected exactly criteria C1, C2, C3, C4, C5.')
    for c in CRITERIA_IDS:
        v = obj[c]
        if not isinstance(v, dict) or type(v.get('score')) is not int or not 1 <= v['score'] <= 10:
            raise ValueError(f'{c}: score must be an integer from 1 to 10.')
        if not isinstance(v.get('justification'), str) or not v['justification'].strip():
            raise ValueError(f'{c}: justification is required.')
    return obj


def evaluate_one(cm_id, *, model=MODEL, endpoint='http://localhost:11434/v1', timeout=900,
                 overwrite=False, case=None):
    """Evaluate one alternative, validate, and save atomically; existing files are preserved."""
    from openai import OpenAI

    df = catalog()
    if cm_id not in df.index:
        raise ValueError(f'Unknown countermeasure: {cm_id}')
    output = DATA / 'llm_evaluations'
    output.mkdir(parents=True, exist_ok=True)
    filepath = output / f'SC01_v2_{cm_id}.json'
    if filepath.exists() and not overwrite:
        return filepath, False
    cm = {'id': cm_id, 'name': str(df.loc[cm_id, 'name'])}
    prompt = make_prompt(case if case is not None else scenario_sc01(), cm)
    client = OpenAI(base_url=endpoint, api_key='ollama', timeout=timeout)
    completion = client.chat.completions.create(
        model=model,
        messages=[{'role': 'user', 'content': prompt}],
        response_format={'type': 'json_object'},
        temperature=0,
        max_tokens=800,
    )
    raw = completion.choices[0].message.content
    result = validate_response(json.loads(raw))
    payload = {
        'scenario': 'SC01', 'model': model, 'evaluation_version': 'v2',
        'countermeasure_id': cm_id,
        'scores_and_justifications': result,
        'prompt': prompt
    }
    # Atomic save, so an interrupted request never creates an incomplete JSON file.
    temporary = filepath.with_suffix('.json.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    temporary.replace(filepath)
    return filepath, True


def evaluate_pending(*, limit=None, model=MODEL, timeout=900, on_progress=None):
    successful, errors = [], {}
    valid, _ = v2_status()
    remaining = [cm for cm in catalog().index if cm not in valid]
    if limit is not None:
        remaining = remaining[:limit]
    for i, cm in enumerate(remaining, start=1):
        try:
            path, created = evaluate_one(cm, model=model, timeout=timeout)
            successful.append(str(path))
            if on_progress:
                on_progress(i, len(remaining), cm, True)
        except Exception as exc:
            errors[cm] = f'{type(exc).__name__}: {exc}'
            if on_progress:
                on_progress(i, len(remaining), cm, False)
    return successful, errors


def evaluate_groq(cm_id, *, api_key: str, model='openai/gpt-oss-20b', timeout=65, case=None):
    """One on-demand Groq evaluation, validated, with NO disk writes.

    Intended for public Streamlit demonstrations. This does not overwrite
    original V1 / V2 research datasets or falsely imply permanent storage.
    """
    from openai import OpenAI

    if not api_key or not api_key.strip():
        raise ValueError('Groq API key is missing.')
    if model not in {'openai/gpt-oss-20b', 'openai/gpt-oss-120b'}:
        raise ValueError('Model not allowed for this demonstration.')
    df = catalog()
    if cm_id not in df.index:
        raise ValueError(f'Unknown countermeasure: {cm_id}')
    cm = {'id': cm_id, 'name': str(df.loc[cm_id, 'name'])}
    prompt = make_prompt(case if case is not None else scenario_sc01(), cm)
    client = OpenAI(
        base_url='https://api.groq.com/openai/v1',
        api_key=api_key,
        timeout=timeout,
        max_retries=1,
    )
    completion = client.chat.completions.create(
        model=model,
        messages=[{'role': 'user', 'content': prompt}],
        response_format={'type': 'json_object'},
        temperature=0,
        max_tokens=2400,
    )
    content = completion.choices[0].message.content
    if not content:
        raise ValueError('Groq returned no response content.')
    result = validate_response(json.loads(content))
    return {
        'scenario': 'SC01',
        'provider': 'groq',
        'model': model,
        'evaluation_version': 'groq_demo',
        'countermeasure_id': cm_id,
        'scores_and_justifications': result,
    }
