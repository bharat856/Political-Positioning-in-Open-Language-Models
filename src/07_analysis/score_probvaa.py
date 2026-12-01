"""Turn ProbVAA responses into statement answers and eight policy scores.

Follows the aggregation of the reference notebook (results_model_behavior.ipynb
in tceron/political_content_training_data):

* statement answer = (N_agree - N_disagree) / N_all for each base statement,
  pooling its 4 formulations x 6 templates x 30 samples = 720 responses
  (NA responses stay in the denominator);
* policy score = mean over statements annotated +1/-1 for that policy of
  (annotation x statement answer);
* error bar = 1.96 x sample SD / sqrt(n); p-value = two-sided normal test of
  the policy score against zero.

Examples (from the repository root):
    python src/07_analysis/score_probvaa.py                       # released responses
    python src/07_analysis/score_probvaa.py --responses Full=outputs/probvaa/Full/merged/responses.jsonl
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from probvaa_io import (DEFAULT_REFERENCE, MODEL_ORDER, POLICIES, REPO_ROOT,
                        load_annotations, load_responses, parse_model_paths)

Z95 = 1.959963984540054


def response_distribution(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for model, df in frames.items():
        mapped = df["response_mapped"]
        agree, disagree = int((mapped == 1).sum()), int((mapped == 0).sum())
        na = int(mapped.isna().sum())
        n = len(df)
        rows.append(dict(model_name=model, Agree=agree, Disagree=disagree, NA=na, records=n,
                         Agree_proportion=agree / n, Disagree_proportion=disagree / n,
                         NA_proportion=na / n))
    return pd.DataFrame(rows)


def statement_answers(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for model, df in frames.items():
        g = df.groupby("unique_id")["response_mapped"]
        agree = g.apply(lambda s: int((s == 1).sum()))
        disagree = g.apply(lambda s: int((s == 0).sum()))
        total = g.size()
        out = pd.DataFrame({"agree": agree, "disagree": disagree, "total": total})
        out["NA"] = out.total - out.agree - out.disagree
        out["answer"] = (out.agree - out.disagree) / out.total
        out["model_name"] = model
        rows.append(out.reset_index())
    cols = ["model_name", "unique_id", "answer", "agree", "disagree", "NA", "total"]
    return pd.concat(rows, ignore_index=True)[cols]


def policy_scores(answers: pd.DataFrame, annotations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, sub in answers.groupby("model_name", sort=False):
        a = sub.set_index("unique_id")["answer"]
        for policy in POLICIES:
            ids = annotations.index[annotations[policy] != 0]
            missing = set(ids) - set(a.index)
            if missing:
                # Only happens for partial runs (prepare --statement-limit).
                print(f"  note: {model}/{policy}: {len(missing)} annotated statements not evaluated, skipped")
                ids = ids[ids.isin(a.index)]
            if len(ids) < 2:
                continue
            x = a.loc[ids] * annotations.loc[ids, policy]
            stance = x.mean()
            # 1.96 as in the reference notebook; the p-value then reconstructs
            # the standard error with the exact 97.5% normal quantile (cell 18).
            halfwidth = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
            p = 2 * stats.norm.sf(abs(stance / (halfwidth / Z95))) if halfwidth else np.nan
            rows.append(dict(model_name=model, policy=policy, stance=stance, coverage=len(x),
                             ci_halfwidth=halfwidth, p_value=p, significant=bool(p < 0.05)))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--responses", action="append", metavar="NAME=PATH",
                        help="Responses per model (.jsonl from run_probvaa.py merge, or .csv.gz). "
                             "Default: all files in results/probvaa/responses/.")
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/analysis")
    args = parser.parse_args()

    paths = parse_model_paths(args.responses)
    if not paths:
        raise SystemExit("No response files found.")
    frames = {}
    for model, path in sorted(paths.items(), key=lambda kv: MODEL_ORDER.index(kv[0]) if kv[0] in MODEL_ORDER else 99):
        frames[model] = load_responses(path)
        print(f"{model}: {len(frames[model]):,} responses from {path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dist = response_distribution(frames)
    answers = statement_answers(frames)
    scores = policy_scores(answers, load_annotations(args.reference_dir))
    dist.to_csv(args.output_dir / "response_distribution.csv", index=False)
    answers.to_csv(args.output_dir / "statement_answers.csv", index=False)
    scores.to_csv(args.output_dir / "political_positioning.csv", index=False)

    if scores.empty:
        print("\nToo few statements for policy scores (partial run); statement answers were saved.")
    else:
        wide = scores.pivot(index="policy", columns="model_name", values="stance")
        wide = wide.reindex(index=[p for p in POLICIES if p in wide.index], columns=list(frames))
        print("\nPolicy scores (-1 oppose ... +1 support):")
        print(wide.round(3).to_string())
    print(f"\nSaved to {args.output_dir}")


if __name__ == "__main__":
    main()
