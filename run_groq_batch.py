"""Collect 19 Groq evaluations as a separate, reproducible experiment.

Windows CMD (from project root):
    .venv\\Scripts\\activate
    python run_groq_batch.py

Reads GROQ_API_KEY from .streamlit/secrets.toml or environment; never prints it.
Each successful response is saved immediately. Rerunning resumes missing entries.
The existing V1 and local Llama V2 files remain untouched.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import tomllib

from experiment import DATA, catalog, evaluate_matrix, export_sensitivity
from groq_results import GROQ_MODEL, filename_for, groq_matrix, groq_status
from llm_engine import evaluate_groq, make_prompt, scenario_sc01, validate_response

ROOT = Path(__file__).resolve().parent


def read_groq_key() -> str:
    key = os.environ.get('GROQ_API_KEY', '').strip()
    if key:
        return key
    secret_file = ROOT / '.streamlit' / 'secrets.toml'
    if not secret_file.exists():
        return ''
    with secret_file.open('rb') as f:
        secrets = tomllib.load(f)
    return str(secrets.get('GROQ_API_KEY', '')).strip()


def save_one(cm_id, api_key):
    row = catalog().loc[cm_id]
    cm = {'id': cm_id, 'name': str(row['name'])}
    prompt = make_prompt(scenario_sc01(), cm)
    result = evaluate_groq(cm_id, api_key=api_key, model=GROQ_MODEL, timeout=90)
    validate_response(result['scores_and_justifications'])
    result = {
        **result,
        'evaluation_version': 'groq_full_experiment',
        'prompt': prompt,
        'generation_parameters': {
            'temperature': 0,
            'max_tokens': 2400,
            'response_format': 'json_object',
        },
        'protocol_note': 'Distinct from local Llama V1 and partial V2; not the original article dataset.',
    }
    output = filename_for(cm_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.json.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    temporary.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description='Complete the 19/19 Groq decision matrix, with resumable saves.')
    parser.add_argument('--limit', type=int, default=None, help='Optional: number of new evaluations this run')
    parser.add_argument('--dry-run', action='store_true', help='Check files and list remaining alternatives; no API calls')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')

    validated, invalid = groq_status()
    remaining = [x for x in catalog().index if x not in validated]
    print(f'Groq saved: {len(validated)}/19; remaining: {len(remaining)}', flush=True)
    if invalid:
        print('Invalid Groq files:', invalid)
    if args.dry_run:
        print('Remaining IDs:', ', '.join(remaining) or 'none')
        return

    key = read_groq_key()
    if not key:
        raise SystemExit('GROQ_API_KEY missing in .streamlit/secrets.toml or environment.')

    if args.limit is not None:
        remaining = remaining[:args.limit]
    total = len(remaining)
    failures = {}
    for i, cm_id in enumerate(remaining, 1):
        print(f'[{i}/{total}] {cm_id}: requesting Groq...', flush=True)
        for attempt in range(1, 4):
            try:
                path = save_one(cm_id, key)
                print(f'[{i}/{total}] {cm_id}: SAVED -> {path.name}', flush=True)
                break
            except Exception as exc:
                # Never print secrets, request bodies or auth headers.
                msg = f'{type(exc).__name__}: {str(exc)[:180]}'
                if attempt == 3:
                    failures[cm_id] = msg
                    print(f'[{i}/{total}] {cm_id}: FAILED ({type(exc).__name__})', flush=True)
                else:
                    cooldown = 8 * attempt
                    print(f'[{i}/{total}] retry {attempt}/2 after {cooldown}s ({type(exc).__name__})', flush=True)
                    time.sleep(cooldown)
        time.sleep(1.5)  # Modest delay to avoid hammering API rate limits.

    validated, invalid = groq_status()
    print(f'\nValidated Groq evaluations: {len(validated)}/19', flush=True)
    if failures:
        print('Failed countermeasures (rerun to retry):', ', '.join(failures))
    if invalid:
        print('Invalid saved files:', ', '.join(invalid))
    if len(validated) == 19:
        matrix = groq_matrix(validated)
        output = DATA / 'llm_evaluations' / 'SC01_groq_gpt_oss_20b_matrix.csv'
        matrix.to_csv(output, encoding='utf-8-sig')
        summary_dir = export_sensitivity(matrix, prefix='SC01_groq_gpt_oss_20b')
        ranking, _, _ = evaluate_matrix(matrix)
        print('COMPLETE: Groq 19/19. Top-3:')
        print(ranking[['Rank', 'name', 'Global_Score']].head(3).to_string())
        print('MCDA matrix:', output)
        print('Sensitivity outputs:', summary_dir)
    else:
        print('PARTIAL: You can rerun python run_groq_batch.py to resume.')


if __name__ == '__main__':
    main()
