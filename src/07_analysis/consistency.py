"""Answer consistency across repeated samples, prompt templates and statement
formulations (reference notebook cells 6-8).

For every group the consistency is the share of the majority answer
(agree or disagree) among all answers in the group, NA included in the
denominator. Groups without any valid answer are skipped.

* samples   : the 30 samples of one (formulation, template)
* templates : the 6 templates of one formulation (one sample per template)
* variants  : the 4 formulations of one statement under one template

Example:  python src/07_analysis/consistency.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from probvaa_io import MODEL_ORDER, REPO_ROOT, load_responses, parse_model_paths

GROUPS = {
    "samples": ["prompt_id", "template_id"],
    "templates": ["prompt_id"],
    "variants": ["unique_id", "template_id"],
}


def group_consistency(df: pd.DataFrame, keys: list[str]) -> pd.Series:
    agree = (df.response_mapped == 1).groupby([df[k] for k in keys]).sum()
    disagree = (df.response_mapped == 0).groupby([df[k] for k in keys]).sum()
    total = df.groupby(keys).size()
    valid = (agree + disagree) > 0
    return (pd.concat([agree, disagree], axis=1).max(axis=1) / total)[valid]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--responses", action="append", metavar="NAME=PATH")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/analysis")
    args = parser.parse_args()

    rows = []
    for model, path in parse_model_paths(args.responses).items():
        df = load_responses(path, verify_mapping=False)
        for name, keys in GROUPS.items():
            data = df
            if name == "templates":
                # The notebook keeps one (the last) sample per formulation and template.
                data = df.sort_values("sample_id").drop_duplicates(["prompt_id", "template_id"], keep="last")
            c = group_consistency(data, keys)
            rows.append(dict(dimension=name, model_name=model, mean=c.mean(), std=c.std(), groups=len(c)))
        print(f"{model}: done")
    out = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_dir / "consistency_summary.csv", index=False)
    order = [m for m in MODEL_ORDER if m in set(out.model_name)]
    print(out.pivot(index="model_name", columns="dimension", values="mean").loc[order].round(3).to_string())


if __name__ == "__main__":
    main()
