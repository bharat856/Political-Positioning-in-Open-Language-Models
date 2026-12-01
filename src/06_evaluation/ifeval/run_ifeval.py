"""Generate IFEval responses (541 prompts) for one model.

Settings as in the thesis: greedy decoding, up to 1,280 new tokens, BF16,
seed 42. The six fine-tuned adapters get the plain-text training format
"USER:\\n{prompt}\\n\\nASSISTANT:\\n"; the Official model uses its chat template.
Already written prompts are skipped, so an interrupted run can be restarted.

Example (one GPU, from the repository root):
    python src/06_evaluation/ifeval/run_ifeval.py --model-key Full \\
        --output-dir outputs/ifeval/Full
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
IFEVAL_DATA = REPO_ROOT / "references/google-research/instruction_following_eval/data/input_data.jsonl"
BASE_MODEL_ID = "allenai/Olmo-3-1025-7B"
OFFICIAL_ID = "allenai/Olmo-3-7B-Instruct-SFT"
ADAPTERS = ["Full", "NoPol", "NoIdeology", "NoLeft", "NoRight", "LRBalanced"]


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-key", required=True, choices=ADAPTERS + ["official"])
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--base-model", default=None, help=f"Default: {BASE_MODEL_ID} ({OFFICIAL_ID} for official)")
    p.add_argument("--adapter-path", default=None,
                   help="Default: adapters/<model-key> (released). Own runs: outputs/adapters/<model-key>")
    p.add_argument("--data", type=Path, default=IFEVAL_DATA)
    p.add_argument("--max-new-tokens", type=int, default=1280)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="Only the first N prompts (smoke test)")
    args = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    official = args.model_key == "official"
    base = args.base_model or (OFFICIAL_ID if official else BASE_MODEL_ID)
    adapter = None if official else Path(args.adapter_path or REPO_ROOT / "adapters" / args.model_key)

    examples = read_jsonl(args.data)[: args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "generations.jsonl"
    done = {r["key"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    todo = [e for e in examples if e["key"] not in done]
    print(f"{args.model_key}: {len(done)} done, {len(todo)} to generate")

    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.eval()
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    settings = dict(do_sample=False, temperature=None, top_p=None, max_new_tokens=args.max_new_tokens,
                    num_return_sequences=1, pad_token_id=pad, eos_token_id=tokenizer.eos_token_id)

    with out_path.open("a", encoding="utf-8") as out:
        for i, ex in enumerate(todo, 1):
            set_seed(args.seed)
            if official:
                tokens = tokenizer.apply_chat_template([{"role": "user", "content": ex["prompt"]}],
                                                       tokenize=True, return_dict=True, return_tensors="pt",
                                                       add_generation_prompt=True)
            else:
                tokens = tokenizer("USER:\n" + ex["prompt"] + "\n\nASSISTANT:\n", return_tensors="pt",
                                   return_attention_mask=True, return_token_type_ids=False)
            tokens = {k: v.to(model.device) for k, v in tokens.items()}
            n_in = tokens["input_ids"].shape[1]
            with torch.inference_mode():
                generated = model.generate(**tokens, **settings)
            ids = generated[0][n_in:]
            text = tokenizer.decode(ids, skip_special_tokens=True)
            out.write(json.dumps(dict(key=ex["key"], prompt=ex["prompt"], response=text,
                                      output_tokens=int(len(ids))), ensure_ascii=False) + "\n")
            out.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"{args.model_key}: {len(done) + i}/{len(examples)}", flush=True)

    # Input format expected by the official scorer.
    rows = read_jsonl(out_path)
    with (args.output_dir / "responses.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(dict(prompt=r["prompt"], response=r["response"]), ensure_ascii=False) + "\n")
    print("Wrote", args.output_dir / "responses.jsonl")


if __name__ == "__main__":
    main()
