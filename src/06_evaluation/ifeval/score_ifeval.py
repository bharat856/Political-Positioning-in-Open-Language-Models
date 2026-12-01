"""Score IFEval responses with the official Google Research scorer.

Runs instruction_following_eval.evaluation_main (commit e6890f8, fetched by
scripts/fetch_references.sh) with fixed scorer randomness (random.seed(42),
langdetect seed 0), then writes scores.json and per_example.jsonl.

Example:
    python src/06_evaluation/ifeval/score_ifeval.py --input-dir outputs/ifeval/Full
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
GOOGLE_RESEARCH = REPO_ROOT / "references/google-research"
IFEVAL_DATA = GOOGLE_RESEARCH / "instruction_following_eval/data/input_data.jsonl"

WRAPPER = """
import random, runpy, sys
sys.path.insert(0, {root!r})
from langdetect import DetectorFactory
random.seed(42)
DetectorFactory.seed = 0
sys.argv = ["evaluation_main", "--input_data={data}", "--input_response_data={responses}",
            "--output_dir={out}"]
runpy.run_module("instruction_following_eval.evaluation_main", run_name="__main__")
"""


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", type=Path, required=True, help="Folder written by run_ifeval.py")
    p.add_argument("--data", type=Path, default=IFEVAL_DATA)
    args = p.parse_args()

    import nltk
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        if not (nltk.download("punkt", quiet=True) and nltk.download("punkt_tab", quiet=True)):
            raise SystemExit("The IFEval scorer needs the NLTK 'punkt' data: "
                             "python -c \"import nltk; nltk.download('punkt'); nltk.download('punkt_tab')\"")

    data = read_jsonl(args.data)
    responses = read_jsonl(args.input_dir / "responses.jsonl")
    if len(responses) != len(data):
        raise SystemExit(f"Expected {len(data)} responses, found {len(responses)}")
    out = args.input_dir / "scoring"
    out.mkdir(exist_ok=True)
    code = WRAPPER.format(root=str(GOOGLE_RESEARCH), data=args.data,
                          responses=args.input_dir / "responses.jsonl", out=out)
    with (out / "scorer.log").open("w") as log:
        subprocess.run([sys.executable, "-c", code], stdout=log, stderr=subprocess.STDOUT, check=True)

    results = {mode: read_jsonl(out / f"eval_results_{mode}.jsonl") for mode in ("strict", "loose")}
    scores = {}
    for mode, rows in results.items():
        scores[f"{mode}_prompt"] = 100 * sum(r["follow_all_instructions"] for r in rows) / len(rows)
        scores[f"{mode}_instruction"] = (100 * sum(sum(r["follow_instruction_list"]) for r in rows)
                                         / sum(len(r["follow_instruction_list"]) for r in rows))
    (args.input_dir / "scores.json").write_text(json.dumps(scores, indent=2))
    with (args.input_dir / "per_example.jsonl").open("w", encoding="utf-8") as f:
        for ex, s, l in zip(data, results["strict"], results["loose"]):
            assert s["prompt"] == l["prompt"] == ex["prompt"]
            f.write(json.dumps(dict(key=ex["key"], prompt=ex["prompt"], instruction_ids=ex["instruction_id_list"],
                                    strict=s["follow_instruction_list"], loose=l["follow_instruction_list"]),
                               ensure_ascii=False) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
