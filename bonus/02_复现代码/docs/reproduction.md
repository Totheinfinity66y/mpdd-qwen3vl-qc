# Reproducing the MPDD experiments

[Overview](../README.md) · [Study design](study.md)

## Hosted notebooks

Import one of the [notebooks](../notebooks) into a fresh Kaggle session. Enable internet access and select a CUDA GPU. Run the cells in order. Each notebook uses the first visible GPU and checks out the same [source snapshot](https://github.com/yiting9510/Fine-Tuning-Multimodal-Large-Models-for-Quality-Inspection/tree/2e9ac828b2bb61a95be5175d6042970be21c401a/scripts). The code snapshot separates the training implementation from the notebook interface. Paths under `/tmp` and `/kaggle/working` are specific to this runtime.

The original full run used a Tesla T4, PyTorch 2.11.0+cu130, Transformers 4.57.6, TRL 0.26.2, PEFT 0.18.1, Accelerate 1.12.0, Datasets 4.5.0 and bitsandbytes 0.49.2. The notebooks retain the host's PyTorch and torchvision builds. GPU kernels and library versions can change sampling even with a fixed seed.

The T4 uses FP16 computation with FP32 trainable adapters. TRL 0.26.2 casts trainable quantized adapter parameters to BF16 during initialization. The training script restores the saved FP32 values before the first FP16 training step. The original experiment applied this adjustment in the notebook. The current implementation handles it in [run.py](../scripts/run.py). On supported newer GPUs the script uses BF16.

## Direct comparison

Run [notebook 04](../notebooks/04_direct_grpo.ipynb) independently to evaluate the direct adapter before and after training. It uses the same training scripts at a [later snapshot](https://github.com/yiting9510/Fine-Tuning-Multimodal-Large-Models-for-Quality-Inspection/tree/fb7af51d8094ce76a8d69ad917f70c2fd42fb40e/scripts) with the archived CoT tables. The compact archive contains the Direct predictions, training diagnostics and a four-row comparison. Append the grounded CoT row from notebook 03 for the five-condition comparison. The two notebooks use different archive layouts. The CPU command below processes the two-branch CoT archive only.

## Local execution

Use a clean Python 3.10 or 3.11 environment and a CUDA-compatible PyTorch installation. The local dependency file retains the earlier PyTorch 2.10.0 and torchvision 0.25.0 pairing. It differs from the hosted environment above. From the repository root, run

```bash
python -m pip install -r requirements.txt
python scripts/prepare.py
python -m unittest discover -s tests -v
```

Obtain [mpdd.zip](https://huggingface.co/datasets/xcyao00/MMR-AD/resolve/main/mpdd.zip) and [lora-cot_generic.zip](https://github.com/Totheinfinity66y/mpdd-qwen3vl-qc/releases/download/lora-v1.0/lora-cot_generic.zip). Place the adapter archive in `archives/`. Verify that the MPDD archive SHA-256 is `017f808398011a01bd9c559cda9f3d9d572e270b210512b48f1f062cd02a7b8c`. Extract the images so that `data/raw/mpdd/bracket_black/train_good/000.png` exists. The release script checks the adapter archive and weights before installation.

```bash
hf download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --local-dir models/Qwen3-VL-4B-Instruct --include '*.json' '*.safetensors' '*.jinja' '*.txt'
python scripts/release.py archives --styles cot_generic
python scripts/series.py check --styles cot_generic
```

### Full paired CoT run

Run this Bash loop with fresh output directories. Each process loads the same starting weights. The 96 unique queries are sampled from 12 strata, with eight per category and label. The evaluation set uses every held-out query.

```bash
set -e
for mode in combined grounded
do
  python scripts/run.py grpo --adapter adapters/cot_generic --style cot_generic \
    --out "runs/$mode/cot_generic" --reward-mode "$mode" --nf4 --checkpointing \
    --seed 42 --side 512 --steps 96 --rl-per-cell 8 --temperature 1.2 \
    --rl-lr 5e-6 --group 4 --micro 1 --beta 0 --max-new 128 \
    --eval-per-cell 0 --eval-batch 1 --eval-max-new 256
  python scripts/release.py archives --styles cot_generic --runs "runs/$mode"
  python scripts/series.py report --styles cot_generic --out "runs/$mode"
done
```

### Outputs and checks

Each branch writes `comparison.csv` and `diagnostics.csv`. The adapter subdirectory contains `experiment.json`, sampled groups, training logs, before-and-after predictions, paired changes and saved weights. Compare the initial adapter hashes, baselines and sample order before interpreting differences.

The hosted paired notebooks also export a compact ZIP with separate `combined/` and `grounded/` directories. After preparing annotations, the following CPU command validates the paired settings, replays the rewards and recomputes the tables from that ZIP.

```bash
python scripts/summarize.py path/to/full-run-logs.zip --out runs/recomputed
```

Compare the three generated CSV files with [results](../results). The compact ZIP omits model tensors. Verifying the saved adapter update itself requires the full output directory and the original adapter. The optional legacy pilot audit in `scripts/audit.py` uses a separate three-adapter archive format.
