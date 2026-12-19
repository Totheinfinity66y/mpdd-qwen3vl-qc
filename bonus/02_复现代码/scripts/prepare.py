"""Fetch only public annotations. Optionally import archived pilot logs for CPU replay."""
import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from mpdd import ROOT, STYLES

BASE = "https://raw.githubusercontent.com/Totheinfinity66y/mpdd-qwen3vl-qc/9129612fce17a9a671e2a570eb9d22baf3b3497d/"
HASHES = {
    "data/mpdd_test_full.json": "4c3a39c73a82c146ee15141cbab4f191a268728394f50b24b28037bb60f59e40",
    "data/mpdd_test_holdout.json": "c311357ba69dba8d10cc8fe49f8945f6ed902fdd687a89ad9db51a64f85b5a3c",
    "data/samples/samples.json": "41d6d8abaa1ff1a783ab9f86bf412da01afe0e4613a45567ce358503217f9f32",
    "data/sft/mpdd_sft_cot_generic.json": "44af34d85e67c14bfc055464aae617a97b984b84e4b36cc6697a4bb145aa362e",
    "data/sft/mpdd_sft_cot_prior.json": "8c1a7971c218176efde78c80a6bba6af6533a2fef1230dce1e3b54001d0bda4f",
    "data/sft/mpdd_sft_direct.json": "64251257de67d2d4a6223c4f1f3d5f3eeff8f3ca936ba0dfec7f25e7b2d04787",
    "data/splits.json": "b2f1a360ef8a0404e7f0a4f6f0c29c8808baafca803a8da9f81cba5d9a57e413",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot_archive", nargs="?", type=Path)
    args = parser.parse_args()
    for name, digest in HASHES.items():
        p = ROOT / name
        if p.exists():
            data = p.read_bytes()
        else:
            with urlopen(BASE+name, timeout=90) as response:
                data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Unexpected content: "+name)
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as f:
                f.write(data)
    if args.pilot_archive:
        with ZipFile(args.pilot_archive) as z:
            for style in STYLES:
                for name in ("sft.json","grpo.json","experiment.json","trainer_state.json","groups.jsonl"):
                    entry, = [s for s in z.namelist() if s.endswith(f"/evidence/{style}/{name}")]
                    p = ROOT/"pilot"/style/name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    data = z.read(entry)
                    if p.exists() and p.read_bytes() != data:
                        raise FileExistsError(p)
                    if not p.exists():
                        p.write_bytes(data)
    print("Verified public MPDD annotations")


if __name__ == "__main__":
    main()
