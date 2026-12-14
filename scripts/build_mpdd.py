"""Build MPDD splits, course MMAD JSON and LlamaFactory SFT JSON.

Requires Pillow. Example:
  python build_mpdd.py --data-root PATH/mpdd --output-dir NEW_DIRECTORY
The output directory must not exist. Course descriptions are read as a Python
literal via AST; the course script is never imported or modified.
"""
import argparse
import ast
import hashlib
import json
import random
from pathlib import Path

from PIL import Image

CLASSES = ('bracket_black', 'bracket_brown', 'bracket_white', 'connector', 'metal_plate', 'tubes')
EXTENSIONS = {'.png', '.jpg', '.jpeg'}
COURSE = Path(__file__).resolve().parents[1] / 'LlamaFactory' / 'eval_anomaly_qwen.py'


def descriptions(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'defect_descriptions' for t in node.targets):
            result = ast.literal_eval(node.value)
            if set(result) != set(CLASSES):
                raise ValueError('Unexpected course description classes')
            return result
    raise ValueError('Course defect_descriptions not found')


def files(directory):
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def one_layout(category, alternatives):
    found = [category / p for p in alternatives if (category / p).is_dir()]
    if len(found) != 1:
        raise ValueError(f'Expected exactly one layout in {category}: {alternatives}')
    return found[0]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path, root):
    return path.relative_to(root).as_posix()


def mask_for(root, image):
    cls, _, defect = image.parts[:3]
    directory = root / cls / 'ground_truth' / defect
    candidates = [directory / (image.stem + '_mask.png'), directory / image.name]
    found = list(dict.fromkeys(p for p in candidates if p.is_file()))
    if len(found) != 1:
        raise ValueError(f'Expected exactly one mask for {image}, found {found}')
    return found[0]


def mask_facts(mask, query):
    with Image.open(query) as image:
        dimensions = image.size
    with Image.open(mask) as image:
        if image.size != dimensions:
            raise ValueError(f'Mask dimensions mismatch: {mask}')
        image = image.convert('L')
        width, height = image.size
        count = sum_x = sum_y = 0
        for i, value in enumerate(image.getdata()):
            if value:
                count += 1
                sum_x += i % width
                sum_y += i // width
    if not count:
        raise ValueError(f'Empty anomaly mask: {mask}')
    x = sum_x / count
    y = sum_y / count
    col = min(2, int(3 * x / width))
    row = min(2, int(3 * y / height))
    region = ('upper', 'middle', 'lower')[row] + '-' + ('left', 'center', 'right')[col]
    fraction = count / (width * height)
    size = 'small' if fraction < .01 else 'medium' if fraction < .1 else 'large'
    return region, size, fraction


def question(cls):
    return f'This is a image of {cls} Is there any defect in the object?'


def prompt(cls, description, style='direct'):
    instruction = ("Answer with the option's letter from the given choices directly! " if style == 'direct' else
                   'Think step by step, then end with Answer: followed by the option letter and a period (for example, Answer: A.). ')
    return (instruction +
            'Following is/are 1 image of normal sample, which can be used as a template to compare the image being queried.'
            'Picture 1: <image>Following is the query image: Picture 2: <image>'
            f'Must carefully check for defects in query image. Following is possible decfect description of the {cls}'
            f'{description}Following is the question list: '
            f'Question 1: {question(cls)} \nA. Yes.\nB. No.\n')


def answer(style, cls, defect, facts):
    letter = 'A' if defect else 'B'
    if style == 'direct':
        return f'Answer: {letter}.'
    # Synthetic supervision, inferred from labels and masks, not verified visual explanations.
    prefix = ('Compare the query with the normal reference. ' if style == 'cot_generic'
              else 'Consider the possible defects in the supplied class description and compare with the normal reference. ')
    if defect:
        region, size, _ = facts
        detail = f'The {region} region suggests a {size} difference from the reference. '
        if style == 'cot_prior':
            detail += f'This is consistent with {defect.replace("_", " ")}. '
    else:
        detail = 'No clear defect is apparent in the comparison. '
    return prefix + detail + f'Answer: {letter}.'


def build(root, output, course, seed, repeat):
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f'Dataset root does not exist: {root}')
    if output.exists():
        raise ValueError(f'Output already exists: {output}')
    if repeat < 1:
        raise ValueError('defect-repeat must be positive')
    desc = descriptions(course)
    rng = random.Random(seed)
    groups, normal, test_normal = {}, {}, {}
    masks = {}
    for cls in CLASSES:
        cat = root / cls
        train_dir = one_layout(cat, ('train_good', 'train/good'))
        test_dir = one_layout(cat, ('test_good', 'test/good'))
        normal[cls] = [relative(p, root) for p in files(train_dir)]
        test_normal[cls] = [relative(p, root) for p in files(test_dir)]
        if len(normal[cls]) < 2 or not test_normal[cls]:
            raise ValueError(f'{cls} needs at least two train normals and one test normal')
        defect_root = cat / 'test'
        if not defect_root.is_dir():
            raise ValueError(f'Missing test directory: {defect_root}')
        directories = sorted(p for p in defect_root.iterdir() if p.is_dir() and p.name != 'good')
        if not directories:
            raise ValueError(f'No defect groups for {cls}')
        for directory in directories:
            imgs = [relative(p, root) for p in files(directory)]
            if len(imgs) < 2:
                raise ValueError(f'Need at least two defect images for stratification: {directory}')
            for rel in imgs:
                masks[rel] = relative(mask_for(root, Path(rel)), root)
            rng.shuffle(imgs)
            count = min(len(imgs) - 1, max(1, round(len(imgs) * .6)))
            groups[f'{cls}/{directory.name}'] = {'train': sorted(imgs[:count]), 'holdout': sorted(imgs[count:])}
    train_defects = sorted(p for g in groups.values() for p in g['train'])
    held_defects = sorted(p for g in groups.values() for p in g['holdout'])
    train_normal = sorted(p for values in normal.values() for p in values)
    held_normal = sorted(p for values in test_normal.values() for p in values)
    train = train_normal + train_defects
    holdout = held_normal + held_defects
    # Reject even byte-identical copies at different paths, including templates.
    hashes = {}
    image_hash = {}
    for split, paths in (('train', train), ('holdout', holdout)):
        for p in paths:
            h = digest(root / p)
            image_hash[p] = h
            if h in hashes and hashes[h][0] != split:
                raise ValueError(f'Identical image across splits: {hashes[h][1]} and {p}')
            hashes[h] = (split, p)
    splits = {'seed': seed, 'defect_train_fraction': .6, 'train_good': train_normal,
              'holdout_good': held_normal, 'defect_groups': groups, 'masks': masks}
    vqa = {}
    for rel in sorted(held_normal + held_defects + train_defects):
        cls = rel.split('/')[0]
        defect = rel in masks
        template = rng.choice(normal[cls])
        vqa[rel] = {'image_path': rel[len(cls) + 1:],
                    'conversation': [{'Question': question(cls), 'Answer': 'A' if defect else 'B',
                                      'Options': {'A': 'Yes.', 'B': 'No.'},
                                      'type': 'Anomaly Detection', 'annotation': True}],
                    'mask_path': masks[rel][len(cls) + 1:] if defect else '',
                    'similar_templates': [template], 'random_templates': [template]}
    datasets = {style: [] for style in ('direct', 'cot_generic', 'cot_prior')}
    for rel in train:
        cls = rel.split('/')[0]
        defect = Path(rel).parent.name if rel in masks else None
        choices = [p for p in normal[cls] if image_hash[p] != image_hash[rel]]
        if not choices:
            raise ValueError(f'No distinct reference image for {rel}')
        rng.shuffle(choices)
        times = repeat if defect else 1
        facts = mask_facts(root / masks[rel], root / rel) if defect else None
        for i in range(times):
            reference = choices[i % len(choices)]
            for style, entries in datasets.items():
                entries.append({'conversations': [{'from': 'human', 'value': prompt(cls, desc[cls], style)},
                                                   {'from': 'gpt', 'value': answer(style, cls, defect, facts)}],
                                'images': [(root / reference).as_posix(), (root / rel).as_posix()]})
    # All validation completes before any output is written. Never overwrite a run.
    output.mkdir(parents=True, exist_ok=False)
    def write(name, value):
        with (output / name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
    write('splits.json', splits)
    write('mpdd_test_full.json', vqa)
    write('mpdd_test_holdout.json', {p: vqa[p] for p in sorted(holdout)})
    info = {}
    for style, entries in datasets.items():
        name = f'mpdd_sft_{style}'
        write(name + '.json', entries)
        info[name] = {'file_name': name + '.json', 'formatting': 'sharegpt',
                      'columns': {'messages': 'conversations', 'images': 'images'}}
    write('dataset_info.json', info)
    return {'train_normal': len(train_normal), 'train_defect': len(train_defects),
            'holdout_normal': len(held_normal), 'holdout_defect': len(held_defects),
            'sft_per_style': len(datasets['direct'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--course-eval', type=Path, default=COURSE)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--defect-repeat', type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(build(args.data_root, args.output_dir, args.course_eval, args.seed, args.defect_repeat)))


if __name__ == '__main__':
    main()
