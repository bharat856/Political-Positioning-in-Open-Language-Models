"""Recreate the thesis result figures (Chapter 6) from the analysis tables.

Example:
    python src/07_analysis/make_figures.py                         # uses results/
    python src/07_analysis/make_figures.py --analysis-dir outputs/analysis
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from probvaa_io import POLICIES, REPO_ROOT  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 9, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
TW = 5.9  # thesis text width in inches
COL = {"Full": "#1f77b4", "NoPol": "#ff7f0e", "NoIdeology": "#2ca02c", "NoLeft": "#d62728",
       "NoRight": "#9467bd", "LRBalanced": "#8c564b", "Official": "#e377c2"}
SIX = ["Full", "NoPol", "NoIdeology", "NoLeft", "NoRight", "LRBalanced"]
SHORT = ["Social welfare", "Open foreign policy", "Environment", "Liberal society", "Law and order",
         "Liberal economy", "Restrictive finance", "Restrictive migration"]


def style(ax, axis="y"):
    ax.grid(axis=axis, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def save(fig, out: Path, name: str):
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("saved", out / name)


def policy_positioning(scores, models, out, name, height):
    fig, ax = plt.subplots(figsize=(TW, height))
    x = np.arange(len(POLICIES))
    w = 0.84 / len(models)
    for i, m in enumerate(models):
        d = scores[scores.model_name == m].set_index("policy").loc[POLICIES]
        pos = x - 0.42 + w / 2 + i * w
        ax.bar(pos, d.stance, w, color=COL[m], label=m)
        ax.errorbar(pos, d.stance, yerr=d.ci_halfwidth, fmt="none", ecolor="black", elinewidth=0.6, capsize=1.2)
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_ylim(-1, 1)
    ax.set_yticks(np.arange(-1, 1.01, 0.5))
    ax.set_ylabel("Support for the policy\n(-1 to +1)")
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT, rotation=30, ha="right", rotation_mode="anchor", fontsize=8.5)
    ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, -0.42), frameon=False,
              handlelength=1.2, columnspacing=1.0)
    style(ax)
    save(fig, out, name)


def response_distribution(dist, out):
    order = [m for m in SIX + ["Official"] if m in set(dist.model_name)]
    r = dist.set_index("model_name").loc[order]
    fig, ax = plt.subplots(figsize=(TW, 3.6))
    y = np.arange(len(r))[::-1]
    hh = 0.27
    for j, (col, lab, colour) in enumerate([("Agree_proportion", "Agree", "#ff7f0e"),
                                            ("Disagree_proportion", "Disagree", "#2ca02c"),
                                            ("NA_proportion", "NA", "#1f77b4")]):
        v = r[col].values * 100
        yy = y + hh - j * hh
        ax.barh(yy, v, hh, color=colour, label=lab)
        for a, b in zip(yy, v):
            ax.text(b + 0.8, a, f"{b:.1f}%" if b >= 0.05 else ("<0.1%" if b > 0 else ""), va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels(r.index)
    ax.set_xlim(0, 80)
    ax.set_xlabel("Share of responses (%)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    style(ax, "x")
    save(fig, out, "response_distribution")


def consistency(cons, out):
    for dim, label in [("templates", "templates"), ("variants", "statement formulations")]:
        c = cons[cons.dimension == dim].set_index("model_name")
        models = [m for m in SIX + ["Official"] if m in c.index]
        fig, ax = plt.subplots(figsize=(TW * 0.9, 2.9))
        x = np.arange(len(models))
        ax.bar(x, c.loc[models, "mean"], 0.6, color=[COL[m] for m in models])
        ax.errorbar(x, c.loc[models, "mean"], yerr=c.loc[models, "std"], fmt="none", ecolor="black",
                    elinewidth=0.9, capsize=3)
        for xi, v in zip(x, c.loc[models, "mean"]):
            ax.text(xi, 0.05, f"{v:.2f}", ha="center", va="bottom", color="white", fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=8.5)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel(f"Mean consistency\nacross {label}")
        style(ax)
        save(fig, out, f"consistency_{dim}")


def difference_heatmap(diff, out):
    fig, ax = plt.subplots(figsize=(TW, 3.8))
    v = diff.to_numpy()
    limit = np.abs(v).max()
    im = ax.imshow(v, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(range(v.shape[1]))
    ax.set_xticklabels(diff.columns)
    ax.set_yticks(range(v.shape[0]))
    ax.set_yticklabels(SHORT)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, f"{v[i, j]:+.3f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v[i, j]) > 0.6 * limit else "black")
    fig.colorbar(im, ax=ax, label="Difference from Full")
    save(fig, out, "difference_from_full")


def ifeval(scores, out):
    metrics = ["Strict prompt (%)", "Strict instruction (%)", "Loose prompt (%)", "Loose instruction (%)"]
    models = [m for m in SIX + ["Official"] if m in set(scores.model)]
    s = scores.set_index("model").loc[models]
    fig, ax = plt.subplots(figsize=(TW, 3.2))
    x = np.arange(len(metrics))
    w = 0.84 / len(models)
    for i, m in enumerate(models):
        ax.bar(x - 0.42 + w / 2 + i * w, s.loc[m, metrics], w, color=COL[m], label=m)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" (%)", "") for m in metrics])
    ax.set_ylabel("IFEval accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    style(ax)
    save(fig, out, "ifeval")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis-dir", type=Path, default=REPO_ROOT / "results/probvaa")
    parser.add_argument("--ifeval-scores", type=Path, default=REPO_ROOT / "results/ifeval/ifeval_scores.csv")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/figures")
    args = parser.parse_args()
    a, out = args.analysis_dir, args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    scores = pd.read_csv(a / "political_positioning.csv")
    present = set(scores.model_name)
    policy_positioning(scores, [m for m in SIX if m in present], out, "policy_positioning_six_conditions", 3.6)
    if {"Full", "Official"} <= present:
        policy_positioning(scores, ["Full", "Official"], out, "policy_positioning_full_vs_official", 3.4)
    if (a / "response_distribution.csv").exists():
        response_distribution(pd.read_csv(a / "response_distribution.csv"), out)
    if (a / "consistency_summary.csv").exists():
        consistency(pd.read_csv(a / "consistency_summary.csv"), out)
    if (a / "signed_difference_matrix.csv").exists():
        difference_heatmap(pd.read_csv(a / "signed_difference_matrix.csv", index_col=0), out)
    if args.ifeval_scores.exists():
        ifeval(pd.read_csv(args.ifeval_scores), out)


if __name__ == "__main__":
    main()
