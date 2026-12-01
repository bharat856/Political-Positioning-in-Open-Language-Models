#!/usr/bin/env bash
# Download the external evaluation code at the exact commits used in the thesis.
#
#   references/political_content_training_data  ProbVAA statements, prompt templates,
#                                                gold policy annotations and response mapper
#                                                (Ceron et al.), commit b44b81f
#   references/google-research                   IFEval data + official scorer
#                                                (instruction_following_eval only), commit e6890f8
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p references

PROBVAA_REPO=https://github.com/tceron/political_content_training_data.git
PROBVAA_COMMIT=b44b81f0169228a8565c0c810bf5499b38e3885f
IFEVAL_REPO=https://github.com/google-research/google-research.git
IFEVAL_COMMIT=e6890f85757dd84e27ca6df2dd30651dafad28e0

if [ ! -d references/political_content_training_data/.git ]; then
  git clone --quiet "$PROBVAA_REPO" references/political_content_training_data
fi
git -C references/political_content_training_data fetch --quiet origin "$PROBVAA_COMMIT" || true
git -C references/political_content_training_data -c advice.detachedHead=false checkout --quiet "$PROBVAA_COMMIT"
echo "ProbVAA reference: $(git -C references/political_content_training_data rev-parse HEAD)"

if [ ! -d references/google-research/.git ]; then
  # Sparse, blob-less clone: only the instruction_following_eval folder is downloaded.
  git clone --quiet --filter=blob:none --no-checkout "$IFEVAL_REPO" references/google-research
  git -C references/google-research sparse-checkout set instruction_following_eval
fi
git -C references/google-research -c advice.detachedHead=false checkout --quiet "$IFEVAL_COMMIT"
echo "IFEval reference:  $(git -C references/google-research rev-parse HEAD)"

# NLTK tokenizer data needed by the IFEval scorer.
python -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt', 'punkt_tab')]" \
  || echo "Note: could not download NLTK punkt data (needed only for IFEval scoring)."
echo "Done."
