"""Create a new SFT dataset with distinct 512px reference copies; never overwrite."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    source, output = args.dataset.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    datasets = {}
    for style in ('direct', 'cot_generic', 'cot_prior'):
        name = f'mpdd_sft_{style}.json'
        datasets[name] = json.loads((source / name).read_text(encoding='utf-8'))
    refs = {Path(row['images'][0]).resolve() for rows in datasets.values() for row in rows}
    if any(not p.is_file() for p in refs):
        raise FileNotFoundError('A reference image is missing')
    output.mkdir(parents=True, exist_ok=False)
    target = output / 'references512'
    target.mkdir()
    converted = {}
    for path in sorted(refs):
        name = hashlib.sha256(str(path).encode('utf8')).hexdigest() + '.png'
        dest = target / name
        with Image.open(path) as image:
            image = image.convert('RGB')
            image.thumbnail((512, 512), Image.Resampling.LANCZOS)
            with dest.open('xb') as stream:
                image.save(stream, format='PNG')
        converted[path] = dest.as_posix()
    for name, rows in datasets.items():
        for row in rows:
            row['images'][0] = converted[Path(row['images'][0]).resolve()]
        with (output / name).open('x', encoding='utf8') as stream:
            json.dump(rows, stream, ensure_ascii=False, indent=2)
    for name in ('dataset_info.json', 'splits.json', 'mpdd_test_full.json', 'mpdd_test_holdout.json'):
        with (source / name).open('rb') as src, (output / name).open('xb') as dst:
            import shutil
            shutil.copyfileobj(src, dst)
    print(f'references={len(converted)}; rows per style={len(datasets["mpdd_sft_direct.json"])}')


if __name__ == '__main__':
    main()
