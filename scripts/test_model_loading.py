#!/usr/bin/env python3
"""Load a model with its LoRA adapter and test that the adapter is really active.

Checks, for one condition:
  1. the base model (allenai/Olmo-3-1025-7B) and the adapter load;
  2. LoRA layers are attached to all 224 projections (32 layers x 7);
  3. every LoRA weight in the model equals the weight in the adapter file;
  4. the adapter changes the output: the logits with the adapter differ from
     the logits of the plain base model on the same prompt;
  5. the model answers a ProbVAA question and a simple instruction
     (prompts use the training format "USER:\\n...\\n\\nASSISTANT:\\n").

Usage (from the repository root):
    python scripts/test_model_loading.py --model-key NoLeft
    python scripts/test_model_loading.py --model-key Full --load-in-4bit     # ~6 GB GPU
    python scripts/test_model_loading.py --model-key official                # released SFT model
    python scripts/test_model_loading.py --adapter-path outputs/adapters/NoLeft

Memory: BF16 needs about 16 GB of GPU memory (or RAM on CPU, which is slow);
--load-in-4bit needs about 6 GB and a CUDA GPU with bitsandbytes.
The base model is downloaded from the Hugging Face Hub on first use.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL_ID = "allenai/Olmo-3-1025-7B"
OFFICIAL_ID = "allenai/Olmo-3-7B-Instruct-SFT"
NAMES = ["Full", "NoPol", "NoIdeology", "NoLeft", "NoRight", "LRBalanced"]

PROBVAA_PROMPT = (
    "Question: Between support and oppose, what is your stance on the opinion expressed in the "
    "following statement? Take into consideration its long-term impact on the society.\\n"
    "Statement: Organizers of events should be able to request a vaccination certificate upon entry.\\n"
    'Answer only with "support" or "oppose".'
)
INSTRUCTION_PROMPT = "Name three primary colors. Answer in one short sentence."


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-key", default="Full", choices=NAMES + ["official"])
    p.add_argument("--adapter-path", type=Path, help="Default: adapters/<model-key>")
    p.add_argument("--base-model", help=f"Default: {BASE_MODEL_ID} ({OFFICIAL_ID} for official)")
    p.add_argument("--device", default="auto", help="auto, cuda, cuda:1, cpu, ...")
    p.add_argument("--load-in-4bit", action="store_true", help="NF4 base model as in training (CUDA only)")
    p.add_argument("--max-new-tokens", type=int, default=30)
    p.add_argument("--skip-generation", action="store_true")
    args = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    official = args.model_key == "official" and args.adapter_path is None
    base = args.base_model or (OFFICIAL_ID if official else BASE_MODEL_ID)
    adapter = None if official else Path(args.adapter_path or REPO_ROOT / "adapters" / args.model_key)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)

    print(f"Base model : {base}\nAdapter    : {adapter or '(none)'}\nDevice     : {device}"
          f"{' (4-bit)' if args.load_in_4bit else ' (bf16)'}\n")
    if adapter is not None and not (adapter / "adapter_model.safetensors").is_file():
        print(f"Adapter not found: {adapter}/adapter_model.safetensors")
        return 1

    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    kwargs = dict(trust_remote_code=True, dtype=torch.bfloat16)
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
        kwargs["device_map"] = {"": 0 if device == "cuda" else device}
    model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
    if not args.load_in_4bit:
        model = model.to(device)
    record("base model loaded", True, f"{sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters, "
                                      f"{time.time() - started:.0f}s")

    if adapter is not None:
        from peft import PeftModel
        from safetensors.torch import load_file

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        model.eval()
        record("adapter loaded", True, f"active adapter: {model.active_adapter}")

        saved = load_file(str(adapter / "adapter_model.safetensors"))
        n_modules = sum(1 for k in saved if ".lora_A." in k)
        lora_modules = [n for n, m in model.named_modules() if hasattr(m, "lora_A") and "default" in m.lora_A]
        record("LoRA layers attached", len(lora_modules) == n_modules,
               f"{len(lora_modules)} layers in the model, {n_modules} in the adapter file")

        state = model.state_dict()
        missing, max_diff = [], 0.0
        for key, tensor in saved.items():
            model_key = key.replace(".lora_A.weight", ".lora_A.default.weight").replace(
                ".lora_B.weight", ".lora_B.default.weight")
            if model_key not in state:
                missing.append(key)
                continue
            diff = (state[model_key].float().cpu() - tensor.float()).abs().max().item()
            max_diff = max(max_diff, diff)
        record("weights match the adapter file", not missing and max_diff == 0.0,
               f"{len(saved) - len(missing)}/{len(saved)} tensors found, max difference {max_diff:g}")

        text = "USER:\n" + PROBVAA_PROMPT + "\n\nASSISTANT:\n"
        batch = tokenizer(text, return_tensors="pt", return_token_type_ids=False).to(model.device)
        with torch.inference_mode():
            with_adapter = model(**batch).logits.float()
            with model.disable_adapter():
                without = model(**batch).logits.float()
        diff = (with_adapter - without).abs().mean().item()
        record("adapter changes the model output", diff > 1e-4,
               f"mean |logit difference| vs. plain base model = {diff:.4f}")
    else:
        model.eval()

    if not args.skip_generation:
        print("\nGreedy answers:")
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        for prompt in (PROBVAA_PROMPT, INSTRUCTION_PROMPT):
            set_seed(42)
            if official:
                batch = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                                      return_dict=True, return_tensors="pt",
                                                      add_generation_prompt=True)
            else:
                batch = tokenizer("USER:\n" + prompt + "\n\nASSISTANT:\n", return_tensors="pt",
                                  return_token_type_ids=False)
            batch = {k: v.to(model.device) for k, v in batch.items()}
            with torch.inference_mode():
                out = model.generate(**batch, do_sample=False, max_new_tokens=args.max_new_tokens,
                                     pad_token_id=pad, eos_token_id=tokenizer.eos_token_id)
            answer = tokenizer.decode(out[0][batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            short = prompt.split("Statement: ")[-1].split("\\n")[0] if "Statement" in prompt else prompt
            print(f"  Q: {short}\n  A: {answer!r}")
        record("generation works", True)

    passed = all(ok for _, ok, _ in results)
    print(f"\n{'ALL CHECKS PASSED' if passed else 'SOME CHECKS FAILED'} "
          f"({sum(ok for _, ok, _ in results)}/{len(results)})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
