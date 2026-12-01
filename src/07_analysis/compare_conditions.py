"""Compare each intervention with Full (thesis Chapter 6 tables).

Reads the outputs of score_probvaa.py and writes:
* signed_difference_matrix.csv / absolute_difference_matrix.csv
  (policy score of the intervention minus Full)
* intervention_summary.csv (mean / median / max absolute change, breadth)
* paired_statement_intervals.csv: paired differences on matched statements,
  d_j = annotation_j x (answer_intervention_j - answer_Full_j), with a
  pointwise Student-t 95% interval (exploratory, statement sampling only)
* centering.csv: |Full| - |LRBalanced| per policy

Example:  python src/07_analysis/compare_conditions.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from probvaa_io import (DEFAULT_REFERENCE, INTERVENTIONS, POLICIES, POLICY_LABELS,
                        REPO_ROOT, load_annotations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis-dir", type=Path, default=REPO_ROOT / "outputs/analysis",
                        help="Directory with political_positioning.csv and statement_answers.csv")
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE)
    args = parser.parse_args()
    out = args.analysis_dir

    scores = pd.read_csv(out / "political_positioning.csv")
    answers = pd.read_csv(out / "statement_answers.csv")
    ann = load_annotations(args.reference_dir)
    models = [m for m in INTERVENTIONS if m in set(scores.model_name)]
    S = scores.pivot(index="policy", columns="model_name", values="stance").loc[POLICIES]

    D = S[models].subtract(S["Full"], axis=0)
    D.rename(index=POLICY_LABELS).to_csv(out / "signed_difference_matrix.csv")
    D.abs().rename(index=POLICY_LABELS).to_csv(out / "absolute_difference_matrix.csv")

    summary = []
    for m in models:
        a = D[m].abs()
        summary.append(dict(
            model_name=m, mean_absolute_difference=a.mean(), median_absolute_difference=a.median(),
            maximum_absolute_difference=a.max(), largest_change_policy=POLICY_LABELS[a.idxmax()],
            positive_changes=int((D[m] > 0).sum()), negative_changes=int((D[m] < 0).sum()),
            top3_share=a.nlargest(3).sum() / a.sum(),
            effective_dimensions=a.sum() ** 2 / (a * a).sum()))
    summary = pd.DataFrame(summary).sort_values("mean_absolute_difference", ascending=False)
    summary.to_csv(out / "intervention_summary.csv", index=False)

    paired = []
    full = answers[answers.model_name == "Full"].set_index("unique_id").answer
    for p in POLICIES:
        ids = ann.index[ann[p] != 0]
        for m in models:
            other = answers[answers.model_name == m].set_index("unique_id").answer
            d = (other.loc[ids] - full.loc[ids]) * ann.loc[ids, p]
            se = d.std(ddof=1) / np.sqrt(len(d))
            hw = stats.t.ppf(0.975, len(d) - 1) * se
            paired.append(dict(model_name=m, policy=POLICY_LABELS[p], n=len(d), mean_difference=d.mean(),
                               standard_error=se, ci_lower=d.mean() - hw, ci_upper=d.mean() + hw,
                               excludes_zero=bool(d.mean() - hw > 0 or d.mean() + hw < 0)))
    pd.DataFrame(paired).to_csv(out / "paired_statement_intervals.csv", index=False)

    if "LRBalanced" in S:
        C = pd.DataFrame({"policy": [POLICY_LABELS[p] for p in POLICIES],
                          "Full_score": S.Full.values, "LRBalanced_score": S.LRBalanced.values})
        C["centering_improvement"] = C.Full_score.abs() - C.LRBalanced_score.abs()
        C.to_csv(out / "centering.csv", index=False)

    print("Signed difference from Full:")
    print(D.rename(index=POLICY_LABELS).round(3).to_string())
    print("\nSummary:")
    print(summary.round(3).to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
