#!/usr/bin/env python3
"""Check the released LoRA adapters without loading any model.

Needs only the Python standard library (no torch, no GPU). For every adapter
in adapters/ it checks that

  1. the file matches its SHA-256 in adapters/SHA256SUMS.txt
     (these are the exact adapters evaluated in the thesis);
  2. the safetensors file is readable and has 448 LoRA tensors
     (32 layers x 7 projections x A/B) in BF16 with rank 16,
     39,976,960 parameters in total;
  3. adapter_config.json has r=16, alpha=32, dropout=0.05, the seven
     target projections and base model allenai/Olmo-3-1025-7B;
  4. the LoRA B matrices are not all zero, i.e. the adapter was trained
     (PEFT initializes B with zeros).

Usage (from the repository root):
    python scripts/check_adapters.py              # all six adapters
    python scripts/check_adapters.py NoLeft Full  # selected adapters
    python scripts/check_adapters.py --adapter-path outputs/adapters/NoLeft
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ADAPTER_DIR = REPO_ROOT / "adapters"
NAMES = ["Full", "NoPol", "NoIdeology", "NoLeft", "NoRight", "LRBalanced"]
TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
EXPECTED_PARAMS = 39_976_960
EXPECTED_TENSORS = 32 * 7 * 2
BASE_MODEL = "allenai/Olmo-3-1025-7B"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_header(path: Path) -> tuple[dict, int]:
    """Return the safetensors JSON header and the byte offset of the data."""
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def check(adapter: Path, expected_hash: str | None) -> list[str]:
    errors: list[str] = []
    weights = adapter / "adapter_model.safetensors"
    config_path = adapter / "adapter_config.json"
    for p in (weights, config_path):
        if not p.is_file():
            return [f"missing {p.name}"]
        if p.stat().st_size < 1024 and p.read_bytes().startswith(b"version https://git-lfs"):
            return [f"{p.name} is a Git LFS pointer, not the real file"]

    if expected_hash is not None:
        actual = sha256(weights)
        if actual != expected_hash:
            errors.append(f"SHA-256 mismatch: {actual[:12]}... (expected {expected_hash[:12]}...)")

    header, offset = read_header(weights)
    lora = {k: v for k, v in header.items() if ".lora_A." in k or ".lora_B." in k}
    params = sum(math.prod(v["shape"]) for v in header.values())
    dtypes = {v["dtype"] for v in header.values()}
    modules = {k.split(".lora_")[0].rsplit(".", 1)[-1] for k in lora}
    ranks = {v["shape"][0] for k, v in lora.items() if ".lora_A." in k} | \
            {v["shape"][1] for k, v in lora.items() if ".lora_B." in k}
    if len(lora) != EXPECTED_TENSORS or len(header) != EXPECTED_TENSORS:
        errors.append(f"{len(lora)} LoRA tensors, expected {EXPECTED_TENSORS}")
    if params != EXPECTED_PARAMS:
        errors.append(f"{params:,} parameters, expected {EXPECTED_PARAMS:,}")
    if dtypes != {"BF16"}:
        errors.append(f"dtypes {sorted(dtypes)}, expected BF16")
    if modules != TARGETS:
        errors.append(f"target modules {sorted(modules)}")
    if ranks != {16}:
        errors.append(f"LoRA ranks {sorted(ranks)}, expected 16")

    # A trained adapter has non-zero B matrices (PEFT initializes them to zero).
    zero_b = 0
    with weights.open("rb") as f:
        for k, v in lora.items():
            if ".lora_B." in k:
                start, end = v["data_offsets"]
                f.seek(offset + start)
                if not any(f.read(end - start)):
                    zero_b += 1
    if zero_b:
        errors.append(f"{zero_b} lora_B matrices are all zero (untrained)")

    cfg = json.loads(config_path.read_text())
    want = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "peft_type": "LORA", "task_type": "CAUSAL_LM"}
    for key, value in want.items():
        if cfg.get(key) != value:
            errors.append(f"adapter_config {key}={cfg.get(key)!r}, expected {value!r}")
    if set(cfg.get("target_modules") or []) != TARGETS:
        errors.append(f"adapter_config target_modules={cfg.get('target_modules')}")
    if cfg.get("base_model_name_or_path") != BASE_MODEL:
        errors.append(f"base_model_name_or_path={cfg.get('base_model_name_or_path')!r}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=f"Adapters in adapters/ (default: {' '.join(NAMES)})")
    parser.add_argument("--adapter-path", type=Path, help="Check one adapter folder instead (no hash check)")
    args = parser.parse_args()

    sums = {}
    sums_file = ADAPTER_DIR / "SHA256SUMS.txt"
    if sums_file.exists():
        for line in sums_file.read_text().splitlines():
            digest, name = line.split()
            sums[name.split("/")[0]] = digest

    targets = [(args.adapter_path.name, args.adapter_path, None)] if args.adapter_path else \
              [(n, ADAPTER_DIR / n, sums.get(n)) for n in (args.names or NAMES)]
    failed = 0
    for name, path, digest in targets:
        errors = check(path, digest)
        status = "OK  " if not errors else "FAIL"
        failed += bool(errors)
        detail = "sha256, 448 BF16 tensors, 39,976,960 params, r16/a32, trained" if not errors else "; ".join(errors)
        print(f"[{status}] {name:<11} {detail}")
    print(f"\n{len(targets) - failed}/{len(targets)} adapters passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
