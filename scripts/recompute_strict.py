"""Recompute format flags and accuracy.csv from saved answers (CPU only).

Needed after a change to the format rule, which does not change the model outputs.
Usage: python -I scripts/recompute_strict.py <results-dir> [<results-dir> ...]
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

EVAL = Path(__file__).with_name('eval_mpdd.py')


def load_module():
    spec = importlib.util.spec_from_file_location('eval_mpdd', EVAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(paths):
    ev = load_module()
    for raw in paths:
        out = Path(raw).resolve()
        answers = out / 'answers.json'
        metadata_path = out / 'metadata.json'
        if not answers.is_file() or not metadata_path.is_file():
            print(f'skip {out}: missing answers.json or metadata.json')
            continue
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        style = metadata['arguments']['prompt_style']
        records = json.loads(answers.read_text(encoding='utf-8'))
        before = sum(not r['format_valid'] for r in records)
        for record in records:
            _, direct, final = ev.parse_answer(record['response'], record['question']['options'])
            record['direct_format_valid'] = direct
            record['reasoning_format_valid'] = final
            record['format_valid'] = direct if style == 'direct' else final
        temp = answers.with_suffix('.json.tmp')
        temp.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
        import os
        os.replace(temp, answers)
        rows = ev.metrics(records)
        with (out / 'accuracy.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        metadata['status'] = 'complete'
        metadata['invalid_format_count'] = sum(not r['format_valid'] for r in records)
        metadata['unparsed_count'] = sum(r['gpt_answer'] is None for r in records)
        temp = metadata_path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(temp, metadata_path)
        print(f'{out.name}: invalid {before} -> {metadata["invalid_format_count"]}; '
              f'accuracy {rows[-1]["Anomaly Detection"]:.2f}; strict {rows[-1]["strict_format_accuracy"]:.2f}')


if __name__ == '__main__':
    main(sys.argv[1:])
