"""Independent course-compatible MPDD evaluation. Run with --help for the CLI."""
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import sys
import time

CLASSES = ('bracket_black', 'bracket_brown', 'bracket_white', 'connector', 'metal_plate', 'tubes')
COURSE = Path(__file__).resolve().parents[1] / 'LlamaFactory' / 'eval_anomaly_qwen.py'


def descriptions(path=COURSE):
    # Read only the literal assignment; do not import or execute the course script.
    tree = ast.parse(path.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'defect_descriptions' for t in node.targets):
            result = ast.literal_eval(node.value)
            if set(result) != set(CLASSES):
                raise ValueError('Unexpected course defect descriptions')
            return result
    raise ValueError('Course defect descriptions not found')


def parts(path):
    return PurePosixPath(str(path).replace('\\', '/')).parts


def classify(path):
    matches = [p for p in parts(path) if p in CLASSES]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one MPDD class in path: {path}')
    return matches[0]


def is_normal(path):
    p = parts(path)
    if 'test_good' in p or any(p[i:i+2] == ('test', 'good') for i in range(len(p)-1)):
        return True
    if 'test' in p:
        return False
    raise ValueError(f'Unknown test image layout: {path}')


def questions(entry):
    keys = [k for k in entry if k.startswith('conversation')]
    if len(keys) != 1 or not entry[keys[0]]:
        raise ValueError('Expected exactly one nonempty conversation')
    result = []
    for i, qa in enumerate(entry[keys[0]]):
        options = qa['Options']
        if not 2 <= len(options) <= 5 or qa['Answer'] not in options:
            raise ValueError('Invalid options or answer')
        mapped = {chr(65 + n): value for n, value in enumerate(options.values())}
        answer = chr(65 + list(options).index(qa['Answer']))
        text = f"Question {i + 1}: {qa['Question']} \n" + ''.join(f'{k}. {v}\n' for k, v in mapped.items())
        result.append(({'type': 'text', 'text': text, 'options': mapped}, answer, qa['type']))
    return result


def parse_answer(response, options):
    # Course parser takes the last standalone uppercase A-E. Reject letters outside
    # the actual choices; do not use its unconditional fuzzy fallback.
    hits = re.findall(r'\b([A-E])\b', response)
    answer = hits[-1] if hits and hits[-1] in options else None
    direct = bool(re.fullmatch(r'\s*(?:Answer:\s*)?[A-E]\.?(?:\s*)', response, re.I)) and answer is not None
    final = bool(re.search(r'Answer:\s*[A-E]\.\s*$', response)) and answer is not None
    return answer, direct, final


def make_payload(image, templates, category, question, style, desc):
    prompt = "Answer with the option's letter from the given choices directly! " if style == 'direct' else 'Think step by step, then end with Answer: followed by the option letter and a period (for example, Answer: A.). '
    content = [{'type': 'text', 'text': prompt}]
    if templates:
        content.append({'type': 'text', 'text': f'Following is/are {len(templates)} image of normal sample, which can be used as a template to compare the image being queried.'})
        content.extend({'type': 'image', 'image': str(p)} for p in templates)
    content += [{'type': 'text', 'text': 'Following is the query image: '},
                {'type': 'image', 'image': str(image)},
                {'type': 'text', 'text': f'Must carefully check for defects in query image. Following is possible decfect description of the {category}'},
                {'type': 'text', 'text': desc[category]},
                {'type': 'text', 'text': 'Following is the question list: '}, question]
    return [{'role': 'user', 'content': content}]


def metrics(records):
    rows = []
    for cls in CLASSES:
        subset = [r for r in records if r['class'] == cls and r['question_type'] == 'Anomaly Detection']
        groups = [[r for r in subset if r['normal'] == normal] for normal in (True, False)]
        rates = [sum(r['correct_answer'] == r['gpt_answer'] for r in g) / len(g) * 100 if g else None for g in groups]
        strict_rates = [sum(r['correct_answer'] == r['gpt_answer'] and r.get('format_valid', False) for r in g) / len(g) * 100 if g else None for g in groups]
        rows.append({'class': cls, 'normal_n': len(groups[0]), 'abnormal_n': len(groups[1]),
                     'normal_accuracy': rates[0], 'abnormal_accuracy': rates[1],
                     'Anomaly Detection': sum(rates)/2 if all(x is not None for x in rates) else None,
                     'strict_format_accuracy': sum(strict_rates)/2 if all(x is not None for x in strict_rates) else None})
    vals = [r['Anomaly Detection'] for r in rows]
    # A six-class average is defined only when both labels occur in every class.
    strict_vals = [r['strict_format_accuracy'] for r in rows]
    rows.append({'class': 'Average', 'normal_n': sum(r['normal_n'] for r in rows),
                 'abnormal_n': sum(r['abnormal_n'] for r in rows), 'normal_accuracy': None,
                 'abnormal_accuracy': None, 'Anomaly Detection': sum(vals)/len(vals) if all(v is not None for v in vals) else None,
                 'strict_format_accuracy': sum(strict_vals)/len(strict_vals) if all(v is not None for v in strict_vals) else None})
    return rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    # Antivirus or the search indexer can hold the target for a moment on Windows.
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    for attempt in range(12):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.5)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-path', required=True, help='Local base or merged full model; adapters must be merged first')
    p.add_argument('--data-path', required=True)
    p.add_argument('--json-path', required=True)
    p.add_argument('--output-dir', required=True, help='New directory; use --resume to continue an interrupted run')
    p.add_argument('--resume', action='store_true', help='Continue the completed questions of an interrupted run in --output-dir')
    p.add_argument('--prompt-style', choices=['direct', 'reasoning'], default='direct')
    p.add_argument('--max-pixels', type=int, default=1280*28*28)
    p.add_argument('--max-new-tokens', type=int, default=128)
    p.add_argument('--few-shot', type=int, default=1)
    p.add_argument('--similar_template', '--similar-template', action='store_true')
    p.add_argument('--smoke', action='store_true', help='Evaluate up to 20 images, covering each class and label when available')
    p.add_argument('--seed', type=int, default=1234)
    a = p.parse_args(argv)
    if a.max_pixels < 1 or a.max_new_tokens < 1 or a.few_shot < 0:
        p.error('pixels and tokens must be positive; few-shot must be nonnegative')
    data, model, source = (Path(x).resolve() for x in (a.data_path, a.model_path, a.json_path))
    if not model.is_dir() or not data.is_dir():
        p.error('model-path and data-path must be existing directories')
    if (model / 'adapter_config.json').exists():
        p.error('Merge the LoRA adapter into a full model before evaluation')
    samples = json.loads(source.read_text(encoding='utf-8'))
    if not isinstance(samples, dict) or not samples:
        raise ValueError('VQA JSON must be a nonempty image-keyed object')
    desc = descriptions()
    if a.smoke:
        # Cover every category and both labels before filling the remaining slots.
        groups = {(cls, normal): [] for cls in CLASSES for normal in (True, False)}
        for image, entry in samples.items():
            groups[(classify(image), is_normal(image))].append((image, entry))
        selected = [group[0] for group in groups.values() if group]
        chosen = {image for image, _ in selected}
        selected += [(image, entry) for image, entry in samples.items() if image not in chosen][:max(0, 20-len(selected))]
    else:
        selected = list(samples.items())
    split_path = source.parent / 'splits.json'
    train_overlap = None
    if split_path.is_file():
        split = json.loads(split_path.read_text(encoding='utf-8'))
        train = set(split['train_good'])
        for group in split['defect_groups'].values():
            train.update(group['train'])
        train_overlap = sum(image in train for image, _ in selected)
        if train_overlap:
            print(f'WARNING: {train_overlap} evaluation images also appear in the training split; results are not independent.', flush=True)
    jobs = []
    for image, entry in selected:
        cls, normal = classify(image), is_normal(image)
        template_key = 'similar_templates' if a.similar_template else 'random_templates'
        templates = entry.get(template_key, [])
        if len(templates) < a.few_shot:
            raise ValueError(f'{image}: {template_key} has fewer than {a.few_shot} templates')
        paths = [data / Path(str(x).replace('\\', '/')) for x in templates[:a.few_shot]]
        query = data / Path(str(image).replace('\\', '/'))
        for path in [query, *paths]:
            if not path.is_file():
                raise FileNotFoundError(path)
        for path in templates[:a.few_shot]:
            if classify(path) != cls:
                raise ValueError(f'Template class mismatch: {image}, {path}')
        for question, answer, kind in questions(entry):
            jobs.append((image, cls, normal, query, paths, question, answer, kind))
    # Imports delayed so data utilities and --help remain usable without the GPU stack.
    import torch
    import transformers
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    output = Path(a.output_dir).resolve()
    existing = []
    if output.exists():
        if not a.resume:
            p.error('output-dir already exists; use a new directory or --resume')
        meta_path = output / 'metadata.json'
        if not meta_path.is_file():
            p.error('cannot resume: metadata.json is missing')
        old = json.loads(meta_path.read_text(encoding='utf-8'))
        old_args, new_args = old.get('arguments', {}), vars(a)
        for key in ('prompt_style', 'max_pixels', 'max_new_tokens', 'few_shot', 'similar_template', 'smoke', 'seed'):
            if old_args.get(key) != new_args.get(key):
                p.error(f'cannot resume: {key} differs from the interrupted run')
        for key in ('model_path', 'data_path', 'json_path'):
            if Path(old_args.get(key, '')).resolve() != Path(new_args[key]).resolve():
                p.error(f'cannot resume: {key} differs from the interrupted run')
        if old.get('json_sha256') != digest(source):
            p.error('cannot resume: VQA JSON changed')
        answers_path = output / 'answers.json'
        if answers_path.is_file():
            existing = json.loads(answers_path.read_text(encoding='utf-8'))
    else:
        output.mkdir(parents=True)
    for index, record in enumerate(existing):
        if index >= len(jobs) or record.get('image') != jobs[index][0] or record.get('correct_answer') != jobs[index][6]:
            p.error(f'cannot resume: saved answer {index} does not match the question list')
    metadata = {'arguments': vars(a), 'model_path': str(model), 'data_path': str(data),
                'json_path': str(source), 'json_sha256': digest(source), 'course_script_sha256': digest(COURSE),
                'evaluator_sha256': digest(Path(__file__)), 'torch_version': torch.__version__,
                'transformers_version': transformers.__version__, 'image_count': len(selected),
                'question_count': len(jobs), 'training_overlap_count': train_overlap,
                'status': 'running', 'generation': {'do_sample': False}, 'resumed_from': len(existing)}
    write_json(output / 'metadata.json', metadata)
    model_obj = Qwen3VLForConditionalGeneration.from_pretrained(str(model), torch_dtype='auto', attn_implementation='sdpa', device_map='auto', local_files_only=True)
    model_obj.eval()
    processor = AutoProcessor.from_pretrained(str(model), min_pixels=min(64*28*28, a.max_pixels), max_pixels=a.max_pixels, local_files_only=True)
    records = list(existing)
    for index, (image, cls, normal, query, paths, question, answer, kind) in enumerate(jobs):
        if index < len(records):
            continue
        messages = make_payload(query, paths, cls, question, a.prompt_style, desc)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, add_vision_id=True)
        images, videos = process_vision_info(messages)
        inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            generated = model_obj.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
        response = processor.batch_decode([generated[0][len(inputs.input_ids[0]):]], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        predicted, direct, final = parse_answer(response, question['options'])
        records.append({'image': image, 'class': cls, 'normal': normal, 'templates': [str(x) for x in paths],
                        'question': question, 'question_type': kind, 'correct_answer': answer,
                        'gpt_answer': predicted, 'response': response, 'direct_format_valid': direct,
                        'reasoning_format_valid': final, 'format_valid': direct if a.prompt_style == 'direct' else final})
        write_json(output / 'answers.json', records)
        print(f'{len(records)}/{len(jobs)} {image}: {predicted} (expected {answer}), format={records[-1]["format_valid"]}', flush=True)
    rows = metrics(records)
    with (output / 'accuracy.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    metadata['status'] = 'complete'
    metadata['invalid_format_count'] = sum(not r['format_valid'] for r in records)
    metadata['unparsed_count'] = sum(r['gpt_answer'] is None for r in records)
    write_json(output / 'metadata.json', metadata)
    print(f'Results: {output}; six-class balanced accuracy: {rows[-1]["Anomaly Detection"]}')


if __name__ == '__main__':
    main()
