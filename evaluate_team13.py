"""Evaluate the deployed Team 13 neural models on the existing held-out split."""
import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_TEST = Path('/mnt/c/Users/welma/Downloads/Team_13_Test.csv')
DIRECTIONS = [('Virac', 'Pandan', 'bcl_South', 'bcl_North'),
              ('Pandan', 'Virac', 'bcl_North', 'bcl_South')]
FIELDS = ['model', 'direction', 'row_id', 'source_text', 'reference',
          'prediction', 'method', 'latency_ms', 'dataset_sha256', 'backend_sha256']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=['mt5', 'nllb'])
    parser.add_argument('--limit', type=int, default=225, help='Rows per direction')
    parser.add_argument('--test', type=Path, default=DEFAULT_TEST)
    args = parser.parse_args()
    if not 1 <= args.limit <= 225:
        parser.error('--limit must be between 1 and 225')

    with args.test.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 225 or any(not (r.get(c) or '').strip()
                               for r in rows for c in ('English', 'Virac', 'Pandan')):
        raise RuntimeError('Expected 225 complete English/Virac/Pandan rows.')
    dataset_hash = digest(args.test)
    backend_hash = digest(ROOT / 'app.py')
    output = ROOT / 'evaluation_results' / f'{args.model}_heldout.csv'
    output.parent.mkdir(exist_ok=True)
    cases = {}
    for source, target, src, tgt in DIRECTIONS:
        direction = f'{source}_to_{target}'
        for i, row in enumerate(rows, 1):
            cases[(direction, i)] = (row[source].strip(), row[target].strip(), src, tgt)

    completed = set()
    if output.exists():
        with output.open(encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                raise RuntimeError('Existing results have an incompatible format.')
            for r in reader:
                key = (r['direction'], int(r['row_id']))
                if (key not in cases or key in completed or r['model'] != args.model
                    or r['dataset_sha256'] != dataset_hash or r['backend_sha256'] != backend_hash
                    or (r['source_text'], r['reference']) != cases[key][:2]
                    or r['prediction'] is None or r['latency_ms'] is None):
                    raise RuntimeError('Existing results do not match this dataset/backend.')
                completed.add(key)
    pending = [(key, case) for key, case in cases.items()
               if key[1] <= args.limit and key not in completed]
    print(f'Model: {args.model}; previously saved: {len(completed)}; pending now: {len(pending)}', flush=True)
    if not pending:
        print(f'No new cases needed. Results: {output}', flush=True)
        return

    import app

    def infer(text, src, tgt):
        result = app.translate(app.TranslateRequest(source_text=text, source_lang=src,
                                                     target_lang=tgt, mode=args.model))
        if result['status'] != 'success' or args.model not in result['method'].lower():
            raise RuntimeError(f'Unexpected translation method/status: {result}')
        return result

    # Load and warm the selected model once. This demo is not scored or saved.
    print('Warming up model (not part of evaluation)...', flush=True)
    infer('Nagdangog ako ning estorya.', 'bcl_South', 'bcl_North')
    new_file = not output.exists()
    with output.open('a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
            f.flush()
        for (direction, i), (text, reference, src, tgt) in pending:
            result = infer(text, src, tgt)
            writer.writerow(dict(model=args.model, direction=direction, row_id=i,
                                 source_text=text, reference=reference,
                                 prediction=result['translated_text'], method=result['method'],
                                 latency_ms=result['inference_latency_ms'],
                                 dataset_sha256=dataset_hash, backend_sha256=backend_hash))
            f.flush()
            completed.add((direction, i))
            print(f'[{len(completed)}/450] {direction} row {i}: '
                  f"{result['inference_latency_ms']} ms", flush=True)
    print(f'=== SAVED {len(completed)}/450 CASES ===', flush=True)
    print(f'Results: {output}', flush=True)


if __name__ == '__main__':
    main()
