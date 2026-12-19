"""Single-GPU Qwen3-VL SFT, online GRPO and paired evaluation. See README.md."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
from importlib.metadata import version

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLConfig, Qwen3VLForConditionalGeneration, set_seed
from trl import GRPOConfig, GRPOTrainer

from mpdd import grounded, ROOT, DATA, STYLES, Pairs, make_rows, stratify, parse, reward, save, append, audit_images


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["pilot", "sft", "grpo", "eval", "replay"])
    p.add_argument("--source", type=Path, help="pilot folder containing both saved adapters for replay")
    p.add_argument("--model", type=Path, default=ROOT / "models/Qwen3-VL-4B-Instruct")
    p.add_argument("--images", type=Path, default=DATA / "raw/mpdd")
    p.add_argument("--adapter", type=Path, help="Existing SFT LoRA on --model, or GRPO LoRA for eval")
    p.add_argument("--merged-sft", action="store_true", help="--model already contains SFT")
    p.add_argument("--processor", type=Path, help="Original processor if absent from merged SFT")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--style", choices=STYLES, default="direct")
    p.add_argument("--nf4", action="store_true")
    p.add_argument("--side", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sft-per-cell", type=int, default=8, help="Per class and label")
    p.add_argument("--rl-per-cell", type=int, default=8, help="0 for all unique queries")
    p.add_argument("--eval-per-cell", type=int, default=0, help="0 for all 291")
    p.add_argument("--sft-batch", type=int, default=4)
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--last-layers", type=int, default=12)
    p.add_argument("--sft-lr", type=float, default=1e-4)
    p.add_argument("--rl-lr", type=float, default=5e-6)
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--temperature", type=float, default=1.1)
    p.add_argument("--reward-mode", choices=["combined", "label", "grounded"], default="combined")
    p.add_argument("--max-new", type=int, help="Default 12 for direct and 128 for CoT")
    p.add_argument("--eval-max-new", type=int, help="Optional separate limit for greedy evaluation")
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--checkpointing", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    a = p.parse_args()
    if a.max_new is None:
        a.max_new = 12 if a.style == "direct" else 128
    if a.eval_max_new is None:
        a.eval_max_new = a.max_new
    if a.mode == "replay":
        if not a.source or a.adapter or a.merged_sft:
            p.error("replay expects --model BASE and --source PILOT_DIR")
        config_path = a.source / "experiment.json"
        if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8"))["args"].get("style", "direct") != a.style:
            p.error("--style must match the pilot being replayed")
        for name in ("sft_adapter", "grpo_adapter"):
            if not (a.source / name / "adapter_model.safetensors").is_file():
                p.error("Missing pilot adapter " + name)
    if a.mode == "grpo" and bool(a.adapter) == a.merged_sft:
        p.error("Use either --adapter SFT_DIR or --merged-sft with --model MERGED_DIR")
    if a.mode in ["sft", "pilot"] and (a.adapter or a.merged_sft):
        p.error("Use grpo for an existing SFT")
    if a.beta and not a.merged_sft:
        p.error("Use beta=0 with an unmerged adapter. Disabling it restores the base, not SFT.")
    if a.group < 2 or a.micro < 1 or a.group % a.micro or a.side < 256 or a.side % 32 or a.steps <= 0:
        p.error("Need G>=2 divisible by micro, side >=256 divisible by 32, positive steps")
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        p.error("This script logs complete groups on one GPU. Run via python on one GPU.")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Use a fresh --out to avoid overwriting an experiment")
    return a


def compatible_config(path):
    """Map the repo's Transformers 5.x RoPE field to the pinned 4.57 schema in memory."""
    cfg = json.loads(path.read_text(encoding="utf-8"))
    text = cfg["text_config"]
    if "rope_parameters" in text and not text.get("rope_scaling"):
        rope = text.pop("rope_parameters")
        text["rope_theta"] = rope.pop("rope_theta", 5000000.0)
        text["rope_scaling"] = rope
        return Qwen3VLConfig.from_dict(cfg)
    return None


def load_model(a):
    kwargs = {}
    config = compatible_config(a.model / "config.json")
    if config is not None:
        kwargs["config"] = config
    if a.nf4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=a.compute_dtype, llm_int8_skip_modules=["visual", "lm_head"])
    proc = AutoProcessor.from_pretrained(a.processor or a.model, local_files_only=True)
    proc.tokenizer.padding_side = "left"
    proc.image_processor.size = {"shortest_edge": 256**2, "longest_edge": a.side**2}
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        a.model, local_files_only=True, dtype=a.compute_dtype, attn_implementation="sdpa",
        device_map={"": 0}, **kwargs)
    model.requires_grad_(False)
    if a.adapter:
        model = PeftModel.from_pretrained(model, str(a.adapter), is_trainable=a.mode != "eval")
    elif a.mode not in ("eval", "replay"):
        n = model.config.text_config.num_hidden_layers
        if not 0 < a.last_layers <= n:
            raise ValueError("Invalid --last-layers")
        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"], layers_to_transform=list(range(n-a.last_layers, n))))
    if a.mode not in ("eval", "replay"):
        model.print_trainable_parameters()
        trainable = [k for k, v in model.named_parameters() if v.requires_grad]
        if not trainable or any("visual" in k or "lora_" not in k for k in trainable):
            raise ValueError("Expected text-only LoRA")
    return model, proc


def batch_inputs(ds, start, n, proc):
    batch = [ds[i] for i in range(start, min(start+n, len(ds)))]
    prompts = [proc.apply_chat_template(x["prompt"], add_generation_prompt=True, tokenize=False)
               for x in batch]
    inputs = proc(text=prompts, images=[x["images"] for x in batch], padding=True, return_tensors="pt")
    return batch, inputs.to("cuda")


def warmup(a, model, proc, rows):
    """One local SFT epoch. Only supervised response tokens and EOS contribute to loss."""
    random.Random(a.seed).shuffle(rows)
    save(a.out / "sft_train.json", rows)
    ds = Pairs(rows, a.images, a.side)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.sft_lr, weight_decay=0)
    start = time.monotonic()
    for i in range(0, len(ds), a.sft_batch):
        batch, x = batch_inputs(ds, i, a.sft_batch, proc)
        answers = [torch.tensor(proc.tokenizer.encode(row["target"], add_special_tokens=False)
                                + [proc.tokenizer.eos_token_id]) for row in rows[i:i+len(batch)]]
        y = torch.nn.utils.rnn.pad_sequence(answers, batch_first=True, padding_value=-100).to("cuda")
        valid = y.ne(-100)
        x["input_ids"] = torch.cat((x["input_ids"], y.masked_fill(~valid, proc.tokenizer.pad_token_id)), dim=1)
        x["attention_mask"] = torch.cat((x["attention_mask"], valid.long()), dim=1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=a.compute_dtype):
            logits = model(**x, use_cache=False, logits_to_keep=y.size(1)+1).logits[:, :-1]
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        record = dict(step=i//a.sft_batch+1, loss=loss.item(), grad_norm=grad.item(),
                      lr=a.sft_lr, seconds=time.monotonic()-start)
        append(a.out / "sft_log.jsonl", record)
        print("SFT", record, flush=True)
    opt.zero_grad(set_to_none=True)
    model.save_pretrained(a.out / "sft_adapter", save_embedding_layers=False)


@torch.inference_mode()
def evaluate(a, model, proc, rows, name):
    model.eval()
    ds = Pairs(rows, a.images, a.side)
    start = time.monotonic()
    answers = []
    for i in range(0, len(ds), a.eval_batch):
        batch, x = batch_inputs(ds, i, a.eval_batch, proc)
        with torch.autocast("cuda", dtype=a.compute_dtype):
            seq = model.generate(**x, do_sample=False, max_new_tokens=a.eval_max_new, use_cache=True,
                                 disable_compile=True, temperature=None, top_p=None, top_k=None)
        ids = seq[:, x["input_ids"].shape[1]:]
        for b, tokens, response in zip(batch, ids, proc.batch_decode(ids, skip_special_tokens=True)):
            pred = parse(response, a.style)
            n = int((tokens != proc.tokenizer.pad_token_id).sum().item())
            record = dict(image=b["uid"], correct_answer=b["label"], gpt_answer=pred,
                          response=response, format_valid=pred is not None, tokens_incl_eos=n,
                          length_limit=bool(n >= a.eval_max_new and proc.tokenizer.eos_token_id not in tokens.tolist()))
            append(a.out / f"{name}.jsonl", record)
            answers.append(record)
        if i % (a.eval_batch * 5) == 0:
            print(name, len(answers), "/", len(ds), round(time.monotonic()-start, 1), "s", flush=True)
    save(a.out / f"{name}.json", answers)


def train_grpo(a, model, proc, rows):
    targets = {r["uid"]: r["target"] for r in rows}
    rows = [{k: v for k, v in row.items() if k != "target"} for row in rows]
    ds = Pairs(rows, a.images, a.side)
    save(a.out / "grpo_pool.json", rows)
    stats = []

    def quality(completions, label, uid, trainer_state, **kwargs):
        texts = [c[-1]["content"] for c in completions]
        if len(texts) != a.group or len(set(uid)) != 1 or len(set(label)) != 1:
            raise ValueError("Incomplete or mixed GRPO group")
        rewards = [(grounded(s, y, a.style, targets[uid[0]]) if a.reward_mode == "grounded"
                    else reward(s, y, a.reward_mode, a.style)) for s, y in zip(texts, label)]
        std = statistics.stdev(rewards)
        record = dict(step=trainer_state.global_step+1, uid=uid[0], label=label[0], outputs=texts,
                      rewards=rewards, std=std, advantages=[(r-statistics.mean(rewards))/(std+1e-4)
                                                           for r in rewards])
        stats.append(record)
        append(a.out / "groups.jsonl", record)
        return rewards

    config = GRPOConfig(
        output_dir=str(a.out / "trainer"), max_steps=a.steps, per_device_train_batch_size=a.micro,
        gradient_accumulation_steps=a.group//a.micro, num_generations=a.group,
        learning_rate=a.rl_lr, lr_scheduler_type="constant", optim="adamw_torch", weight_decay=0.0,
        bf16=a.compute_dtype == torch.bfloat16, fp16=a.compute_dtype == torch.float16, gradient_checkpointing=a.checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if a.checkpointing else None,
        temperature=a.temperature, top_p=1.0, top_k=0, max_completion_length=a.max_new,
        beta=a.beta, epsilon=0.2, loss_type="grpo", scale_rewards="group", num_iterations=1,
        disable_dropout=True, logging_steps=1, report_to="none", save_strategy="no",
        seed=a.seed, data_seed=a.seed, remove_unused_columns=False, disable_tqdm=True,
        dataloader_pin_memory=False, dataloader_num_workers=0)
    # TRL 0.26.2 casts quantized adapters to BF16 during initialization.
    # Preserve FP32 values before that cast for CUDA FP16 gradient scaling.
    snapshot = {}
    if a.compute_dtype == torch.float16:
        snapshot = {k: p.detach().float().cpu().clone()
                    for k, p in model.named_parameters() if p.requires_grad}
    trainer = GRPOTrainer(model=model, processing_class=proc, reward_funcs=quality, args=config,
                          train_dataset=ds)
    if snapshot:
        with torch.no_grad():
            for k, p in model.named_parameters():
                if p.requires_grad:
                    p.data = snapshot[k].to(p.device)
        del snapshot
    weights = {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}
    trainer.train()
    trainer.save_state()
    save(a.out / "grpo_log.json", trainer.state.log_history)
    delta = math.sqrt(sum((p.detach().cpu().float() - weights[k].float()).square().sum().item()
                          for k, p in model.named_parameters() if k in weights))
    summary = dict(groups=len(stats), nonconstant=sum(s["std"] > 0 for s in stats),
                   different_decisions=sum({parse(x, a.style) for x in s["outputs"]} >= {"A", "B"} for s in stats),
                   lora_delta_l2=delta, nonzero_grad_steps=sum(log.get("grad_norm", 0) > 0
                                                            for log in trainer.state.log_history),
                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    print("GRPO", summary, flush=True)
    save(a.out / "updates.json", summary)
    if not (summary["nonconstant"] and summary["nonzero_grad_steps"] and delta > 0):
        raise RuntimeError("No effective update. Check samples or increase group size / temperature.")
    model.save_pretrained(a.out / "grpo_adapter", save_embedding_layers=False)
    if model.is_gradient_checkpointing:
        model.gradient_checkpointing_disable()


def main():
    a = options()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 7:
        raise RuntimeError("Requires a CUDA GPU with compute capability 7.0 or newer")
    set_seed(a.seed)
    torch.set_num_threads(4)
    train, test = make_rows(a.seed, a.style)
    audit = audit_images(a.images, train, test)
    ev = stratify(test, a.eval_per_cell, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    save(a.out / "experiment.json", dict(args={k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()},
         input_lora_sha256=hashlib.sha256((a.adapter/"adapter_model.safetensors").read_bytes()).hexdigest()
         if a.adapter and (a.adapter/"adapter_model.safetensors").is_file() else None,
         split=audit, gpu=torch.cuda.get_device_name(), versions={k:version(k) for k in
         ["transformers","torch","trl","peft","accelerate","datasets"] + (["bitsandbytes"] if a.nf4 else [])}))
    save(a.out / "eval_manifest.json", ev)
    a.compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    model, proc = load_model(a)
    if a.mode == "replay":
        # Reload each saved adapter on the same base, using identical decoding on all arms.
        evaluate(a, model, proc, ev, "base")
        model = PeftModel.from_pretrained(model, str(a.source / "sft_adapter"), is_trainable=False)
        evaluate(a, model, proc, ev, "sft")
        model.load_adapter(str(a.source / "grpo_adapter"), adapter_name="rl", is_trainable=False)
        model.set_adapter("rl")
        evaluate(a, model, proc, ev, "grpo")
        return
    if a.mode in ("pilot", "sft"):
        warmup(a, model, proc, stratify(train, a.sft_per_cell, a.seed))
    if not a.skip_eval:
        evaluate(a, model, proc, ev, "predictions" if a.mode == "eval" else "sft")
    if a.mode in ("pilot", "grpo"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        train_grpo(a, model, proc, stratify(train, a.rl_per_cell, a.seed+1))
        if not a.skip_eval:
            gc.collect()
            torch.cuda.empty_cache()
            evaluate(a, model, proc, ev, "grpo")


if __name__ == "__main__":
    main()
