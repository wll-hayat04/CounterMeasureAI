"""Resume all 19 Llama v2 evaluations from Windows CMD or PowerShell.
Run: python run_all.py --limit 3  (or omit --limit for all remaining).
"""
import argparse
from experiment import v2_status, load_v1, matrix_from_v2, export_sensitivity, evaluate_matrix
from llm_engine import evaluate_pending


def main():
    parser = argparse.ArgumentParser(description='CounterMeasureAI resumable local Llama experiment')
    parser.add_argument('--limit', type=int, default=None, help='Maximum new evaluations this execution')
    parser.add_argument('--model', default='llama3.1:8b')
    parser.add_argument('--timeout', type=int, default=900)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be a positive integer.')
    v1, v1_path = load_v1()
    print('V1:', str(v1_path) if v1 is not None else 'not found')
    before, invalid = v2_status()
    print(f'V2 already validated: {len(before)}/19')
    if invalid:
        print('Invalid saved files:', invalid)

    def report(i, total, cm_id, ok):
        print(f'[{i}/{total}] {cm_id}: {"SAVED" if ok else "ERROR"}', flush=True)

    completed, errors = evaluate_pending(limit=args.limit, model=args.model,
                                         timeout=args.timeout, on_progress=report)
    print('New evaluations saved:', len(completed))
    for cm, err in errors.items():
        print(f'ERROR for {cm}: {err}')
    valid, invalid = v2_status()
    print(f'V2 valid evaluations: {len(valid)}/19')
    if len(valid) == 19:
        x = matrix_from_v2(valid)
        folder = export_sensitivity(x, 'SC01_v2')
        rank, _, _ = evaluate_matrix(x)
        print('V2 top three (ties retain true rank):')
        print(rank[['Rank','name','Global_Score']].head(3).to_string())
        print('V2 sensitivity CSVs saved to:', folder)


if __name__ == '__main__':
    main()
