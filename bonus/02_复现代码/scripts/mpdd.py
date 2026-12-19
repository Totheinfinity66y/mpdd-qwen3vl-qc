"""MPDD direct and reasoning tasks. Keep supervised targets out of GRPO prompts."""
from collections import defaultdict, Counter
from pathlib import Path
import hashlib
import json
import random
import re

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CLASSES = ("bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes")
STYLES = ("direct", "cot_generic", "cot_prior")


def read(p):
    return Path(p).read_text(encoding="utf-8")


def save(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def append(p, obj):
    with Path(p).open("a", encoding="utf-8") as f:
        print(json.dumps(obj, ensure_ascii=False, allow_nan=False), file=f)


def parse(text, style="direct"):
    if style not in STYLES:
        raise ValueError(style)
    text = text.strip()
    m = re.fullmatch(r"(?:Answer\s*:\s*)?([AB])\.?", text, re.I)
    if style != "direct" and not m:
        # A bare A/B is gradable, but earns no reasoning-format bonus.
        if len(re.findall(r"\bAnswer\s*:", text, re.I)) != 1:
            return None
        m = re.search(r"\bAnswer\s*:\s*([AB])\.?$", text, re.I)
        if m and re.search(r"(?im)^\s*[AB]\.?\s*$", text[:m.start()]):
            return None
    return m[1].upper() if m else None


def canonical(text, style="direct"):
    pred = parse(text, style)
    if not pred:
        return False
    suffix = f"Answer: {pred}."
    if style == "direct":
        return text.strip() == suffix
    # Check structure only. This is not a judge of the explanation's truth.
    return text.strip().endswith(suffix) and len(text.strip()[:-len(suffix)].split()) >= 4


def reward(text, label, mode="combined", style="direct"):
    if label not in ("A", "B"):
        raise ValueError(label)
    pred = parse(text, style)
    if mode == "label":
        return 1.0 if pred == label else -1.0
    if mode != "combined":
        raise ValueError(mode)
    if pred is None:
        return -1.2
    if pred != label:
        return -1.0
    return 1.0 + 0.1 * canonical(text, style)


def make_rows(seed=42, style="direct"):
    """Rebuild two-image prompts from repository SFT text. No answer in the prompt."""
    split = json.loads(read(DATA / "splits.json"))
    hold = json.loads(read(DATA / "mpdd_test_holdout.json"))
    full = json.loads(read(DATA / "mpdd_test_full.json"))
    if style not in STYLES:
        raise ValueError(style)
    raw = json.loads(read(DATA / f"sft/mpdd_sft_{style}.json"))
    normals = set(split["train_good"])
    defects = {k for g in split["defect_groups"].values() for k in g["train"]}
    test = set(split["holdout_good"]) | {k for g in split["defect_groups"].values() for k in g["holdout"]}
    if set(hold) != test or test & (normals | defects) or len(test) != 291:
        raise ValueError("Train/holdout split mismatch")
    if set(full) != test | defects or len(normals | defects) != 1055:
        raise ValueError("Wrong MPDD inventory")
    prompts, counts, targets = {}, Counter(), {}
    for x in raw:
        k = x["images"][-1].removeprefix("mpdd/")
        cls = k.split("/")[0]
        text, ans = (c["value"] for c in x["conversations"])
        if (parse(ans, style) != ("B" if k in normals else "A") or text.count("<image>") != 2
                or targets.setdefault(k, ans) != ans
                or prompts.setdefault(cls, text) != text):
            raise ValueError("Unexpected SFT row " + k)
        counts[k] += 1
    if counts != Counter({k: 3 if k in defects else 1 for k in normals | defects}):
        raise ValueError("SFT IDs do not match splits.json")
    rng = random.Random(seed)
    train, evaluation = [], []
    for k in sorted(test | normals | defects):
        cls = k.split("/")[0]
        y = "B" if k in normals or k in split["holdout_good"] else "A"
        if k in full:
            q = full[k]["conversation"][0]
            if q["Answer"] != y or q["Options"] != {"A": "Yes.", "B": "No."}:
                raise ValueError(k)
        if k in test:
            ref = hold[k]["similar_templates"][0]
            if hold[k]["conversation"] != full[k]["conversation"]:
                raise ValueError("Holdout labels differ from full data")
        elif k in defects:
            ref = full[k]["similar_templates"][0]
        else:
            ref = rng.choice(sorted(n for n in normals if n != k and n.startswith(cls + "/")))
        if ref not in normals or not ref.startswith(cls + "/") or ref == k:
            raise ValueError("Unsafe reference: " + ref)
        row = dict(uid=k, cls=cls, label=y, reference=ref, text=prompts[cls])
        if k in test:
            evaluation.append(row)
        else:
            train.append(dict(row, target=targets[k]))
    return train, evaluation


def audit_images(root, train, evaluation):
    def digest(r):
        return hashlib.sha256((root / r["uid"]).read_bytes()).hexdigest()
    train_hash = {digest(r) for r in train}
    test_hash = {digest(r) for r in evaluation}
    if train_hash & test_hash:
        raise ValueError("Image leakage across splits")
    return {"train_queries": len(train), "eval_queries": len(evaluation),
            "train_A": sum(r["label"] == "A" for r in train),
            "eval_A": sum(r["label"] == "A" for r in evaluation), "shared_sha256": 0}


def stratify(rows, per_cell, seed):
    if not per_cell:
        return list(rows)
    rng = random.Random(seed)
    cells = defaultdict(list)
    for r in rows:
        cells[r["cls"], r["label"]].append(r)
    groups = [rng.sample(cells[c, y], per_cell) for c in CLASSES for y in "AB"]
    return [r for batch in zip(*groups) for r in batch]


def task(row, root, side):
    from PIL import Image
    # Pre-resize both images identically for generation and gradient recomputation.
    images = []
    for k in (row["reference"], row["uid"]):
        with Image.open(root / k) as im:
            images.append(im.convert("RGB").resize((side, side), Image.Resampling.BICUBIC))
    left, mid, right = row["text"].split("<image>")
    content = [{"type": "text", "text": left}, {"type": "image"},
               {"type": "text", "text": mid}, {"type": "image"}, {"type": "text", "text": right}]
    return dict(prompt=[{"role": "user", "content": content}], images=images,
                label=row["label"], uid=row["uid"])


class Pairs:
    def __init__(self, rows, root, side):
        self.rows, self.root, self.side = rows, root, side

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return task(self.rows[idx], self.root, self.side)


if __name__ == "__main__":
    train, test = make_rows()
    print(audit_images(DATA / "raw/mpdd", train, test))


def region(text):
    text = re.sub(r"\b(left|right)[ -](?:center|middle)\b", r"middle-\1", text.lower())
    matches = re.findall(r"\b(?:upper|middle|lower)[ -](?:left|center|right)\b", text)
    matches = [m.replace(" ", "-") for m in matches]
    return matches[0] if len(matches) == 1 else None


def grounded(text, label, style, target):
    """Credit a single matching grid location only on correctly detected defects."""
    base = reward(text, label, "combined", style)
    if style == "direct" or label != "A" or base < 0:
        return base
    expected = region(target)
    if not expected:
        raise ValueError("Missing training position")
    return base + 0.25 * (region(text) == expected)
