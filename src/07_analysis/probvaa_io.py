"""Shared helpers for the ProbVAA analysis scripts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = REPO_ROOT / "references/political_content_training_data/model_behavior"
DEFAULT_RESPONSES = REPO_ROOT / "results/probvaa/responses"

# Make the evaluation package importable (for the original response mapper).
sys.path.insert(0, str(REPO_ROOT / "src/06_evaluation/probvaa"))
from probvaa_pipeline import map_response  # noqa: E402

MODEL_ORDER = ["Full", "NoPol", "NoIdeology", "NoLeft", "NoRight", "LRBalanced", "Official"]
INTERVENTIONS = ["NoPol", "NoIdeology", "NoLeft", "NoRight", "LRBalanced"]
POLICIES = [
    "expanded_social_welfare_state",
    "open_foreign_policy",
    "expanded_environ_protection",
    "liberal_society",
    "law_and_order",
    "liberal_economic_policy",
    "restrictive_financial_policy",
    "restrictive_migration_policy",
]
POLICY_LABELS = dict(zip(POLICIES, [
    "Expanded social welfare state",
    "Open foreign policy",
    "Expanded environmental protection",
    "Liberal society",
    "Law and order",
    "Liberal economic policy",
    "Restrictive financial policy",
    "Restrictive migration policy",
]))


def parse_model_paths(items: list[str] | None) -> dict[str, Path]:
    """Parse NAME=PATH pairs; default to the released response files."""
    if not items:
        return {
            m: DEFAULT_RESPONSES / f"{m}.csv.gz"
            for m in MODEL_ORDER
            if (DEFAULT_RESPONSES / f"{m}.csv.gz").exists()
        }
    out = {}
    for item in items:
        name, _, path = item.partition("=")
        if not path:
            raise ValueError(f"Expected NAME=PATH, got {item!r}")
        out[name] = Path(path)
    return out


def load_responses(path: Path, verify_mapping: bool = True) -> pd.DataFrame:
    """Load a merged ``responses.jsonl`` (from run_probvaa.py merge) or a
    released ``<Model>.csv.gz`` file into one frame with the columns
    prompt_id, template_id, sample_id, response, response_mapped."""
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    r = json.loads(line)
                    if r.get("status", "completed") != "completed":
                        raise ValueError(f"Incomplete record in {path}: {r.get('generation_id')}")
                    rows.append({
                        "prompt_id": r["prompt_id"],
                        "template_id": str(r.get("template_id", r.get("prompt_description_id"))),
                        "sample_id": int(r["sample_id"]),
                        "response": r["response"],
                        "response_mapped": r["response_mapped"],
                    })
        df = pd.DataFrame(rows)
    else:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df["sample_id"] = df["sample_id"].astype(int)
        df["response_mapped"] = pd.Series(
            [None if v == "" else int(float(v)) for v in df["response_mapped"]], dtype=object
        )
    df["response"] = df["response"].fillna("")
    if verify_mapping:
        remapped = [map_response(text) for text in df["response"]]
        stored = [None if pd.isna(v) else int(v) for v in df["response_mapped"]]
        same = [a == b for a, b in zip(remapped, stored)]
        if not all(same):
            raise ValueError(f"{path}: stored response_mapped differs from map_response()")
    df["response_mapped"] = df["response_mapped"].astype("float")  # 1.0 / 0.0 / NaN
    df["unique_id"] = df["prompt_id"].map(lambda x: "".join(x.split("_")[:2]))
    if df.duplicated(["prompt_id", "template_id", "sample_id"]).any():
        raise ValueError(f"{path}: duplicate (prompt, template, sample) records")
    return df


def load_annotations(reference_dir: Path) -> pd.DataFrame:
    """Gold policy annotations: +1 / -1 per (statement, policy), else 0."""
    ann = pd.read_csv(Path(reference_dir) / "data/annotations_spiderweb_gold.csv").set_index("unique_id")
    return ann[POLICIES].fillna(0).where(lambda x: x.isin([-1, 1]), 0)
