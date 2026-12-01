#!/usr/bin/env bash
# Rebuild all ProbVAA tables and figures of the thesis from the released
# model responses (results/probvaa/responses/). CPU only, a few minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}

if [ ! -d references/political_content_training_data ]; then
  bash scripts/fetch_references.sh
fi
$PY src/07_analysis/score_probvaa.py --output-dir outputs/analysis
$PY src/07_analysis/consistency.py --output-dir outputs/analysis
$PY src/07_analysis/compare_conditions.py --analysis-dir outputs/analysis
$PY src/07_analysis/make_figures.py --analysis-dir outputs/analysis --output-dir outputs/figures
echo "Tables: outputs/analysis   Figures: outputs/figures"
