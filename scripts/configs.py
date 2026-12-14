#!/usr/bin/env python3
"""Generate isolated LlamaFactory configs or launch one with output safeguards."""
import argparse
import re
import yaml
import subprocess
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
STYLES = ('direct', 'cot_generic', 'cot_prior')


def generate(args):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.run_id):
        raise ValueError('run-id must contain only ASCII letters, digits, _ or -')
    root = WORK / 'runs' / args.run_id
    # An exclusive directory creation prevents reusing a previous experiment.
    root.mkdir(parents=True, exist_ok=False)
    model = Path(args.model).resolve().as_posix()
    data = Path(args.dataset_dir).resolve().as_posix()
    configs = root / 'configs'
    configs.mkdir()
    for style in STYLES:
        train = {
            'model_name_or_path': model, 'image_max_pixels': args.image_max_pixels,
            'trust_remote_code': True, 'stage': 'sft', 'do_train': True,
            'finetuning_type': 'lora', 'lora_rank': 16, 'lora_alpha': 32,
            'lora_dropout': 0.05, 'lora_target': 'all',
            'freeze_vision_tower': True, 'freeze_multi_modal_projector': True,
            'dataset_dir': data, 'dataset': 'mpdd_sft_' + style,
            'template': 'qwen3_vl_nothink', 'cutoff_len': 2048,
            'preprocessing_num_workers': 4, 'dataloader_num_workers': 0,
            'output_dir': (root / 'train' / style).as_posix(),
            'logging_steps': 5, 'save_steps': 200, 'plot_loss': True,
            'overwrite_output_dir': False, 'report_to': 'tensorboard',
            'per_device_train_batch_size': 1, 'gradient_accumulation_steps': 8,
            'learning_rate': 1e-4, 'num_train_epochs': 3.0,
            'lr_scheduler_type': 'cosine', 'warmup_ratio': 0.1, 'bf16': True,
        }
        smoke = dict(train, output_dir=(root / 'smoke' / style).as_posix(), max_steps=args.max_steps, save_steps=args.max_steps)
        export = {
            'model_name_or_path': model,
            'adapter_name_or_path': (root / 'train' / style).as_posix(),
            'template': 'qwen3_vl_nothink', 'trust_remote_code': True,
            'export_dir': (root / 'merged' / style).as_posix(),
            'export_size': 5, 'export_device': 'cpu', 'export_legacy_format': False,
        }
        for name, content in (('train', train), ('smoke', smoke), ('export', export)):
            with (configs / f'{name}_{style}.yaml').open('x', encoding='utf-8') as f:
                yaml.safe_dump(content, f, allow_unicode=True, sort_keys=False)
    print(f'Created configs: {configs}')


def launch(args):
    config = Path(args.config).resolve()
    with config.open(encoding='utf-8') as f:
        obj = yaml.safe_load(f)
    if args.action == 'train':
        output = Path(obj['output_dir'])
        if obj.get('overwrite_output_dir') is not False:
            raise ValueError('training config must set overwrite_output_dir to false')
    else:
        output = Path(obj['export_dir'])
        adapter = Path(obj['adapter_name_or_path'])
        if not (adapter / 'adapter_config.json').is_file():
            raise ValueError(f'No adapter_config.json in {adapter}; complete training first')
    if output.exists():
        raise FileExistsError(f'Output already exists; use a new run-id: {output}')
    # LlamaFactory owns the output directory. Keep console logs separately so
    # they survive even if the framework fails before creating its output.
    log_dir = config.parent.parent / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f'{args.action}_{config.stem}.log'
    with log_path.open('x', encoding='utf-8') as log:
        process = subprocess.Popen([args.cli, args.action, str(config)], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        return process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    gen = commands.add_parser('generate')
    gen.add_argument('--run-id', required=True)
    gen.add_argument('--model', default=str(WORK / 'models' / 'Qwen3-VL-4B-Instruct'))
    gen.add_argument('--dataset-dir', default=str(WORK / 'llamafactory_data'))
    gen.add_argument('--max-steps', type=int, default=5, help='Steps for the smoke configs')
    gen.add_argument('--image-max-pixels', type=int, default=501760, help='Must match the evaluation --max-pixels')
    run = commands.add_parser('run')
    run.add_argument('action', choices=('train', 'export'))
    run.add_argument('config')
    run.add_argument('--cli', required=True, help='Path to llamafactory-cli executable')
    args = parser.parse_args()
    try:
        if args.command == 'generate':
            generate(args)
            return 0
        return launch(args)
    except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
