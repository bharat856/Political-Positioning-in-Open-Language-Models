#!/usr/bin/env bash
# Train one condition with QLoRA and evaluate it with ProbVAA and IFEval.
#
#   scripts/run_condition.sh <condition> [num_gpus]
#
#   condition: full | no_pol | no_ideology | no_left | no_right | lr_balanced
#   num_gpus : 1, 2, 4 (thesis) or 8. Gradient accumulation is set so that the
#              effective batch size stays 64 (1 x accumulation x num_gpus).
#
# Needs data/processed/dolci_olmo3_sft/dolci_instruct_sft_7b_flattened.jsonl
# (python src/01_data/flatten_dolci.py) and references/ (scripts/fetch_references.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
COND=${1:?usage: scripts/run_condition.sh <condition> [num_gpus]}
NGPU=${2:-4}

case "$COND" in
  full) NAME=Full ;; no_pol) NAME=NoPol ;; no_ideology) NAME=NoIdeology ;;
  no_left) NAME=NoLeft ;; no_right) NAME=NoRight ;; lr_balanced) NAME=LRBalanced ;;
  *) echo "Unknown condition: $COND" >&2; exit 1 ;;
esac
case "$NGPU" in 1|2|4|8) ;; *) echo "num_gpus must be 1, 2, 4 or 8" >&2; exit 1 ;; esac
GA=$((64 / NGPU))

echo "== Training $NAME on $NGPU GPU(s), gradient accumulation $GA"
if [ ! -f "outputs/adapters/$NAME/adapter_model.safetensors" ]; then
  torchrun --standalone --nproc_per_node="$NGPU" src/05_training/train_qlora.py \
    --condition "$COND" --output-dir "outputs/adapters/$NAME" \
    --full-dataset-pass --gradient-accumulation-steps "$GA"
fi

echo "== Checking the new adapter"
$PY scripts/check_adapters.py --adapter-path "outputs/adapters/$NAME" || true

echo "== ProbVAA ($NAME)"
P=outputs/probvaa/$NAME
[ -f "$P/tasks.jsonl" ] || $PY src/06_evaluation/probvaa/run_probvaa.py prepare \
  --model-key "$NAME" --world-size 1 --output-dir "$P"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} $PY src/06_evaluation/probvaa/run_probvaa.py worker \
  --model-key "$NAME" --manifest "$P/tasks.jsonl" --worker-id 0 --world-size 1 --output "$P/worker0.jsonl" \
  --adapter-path "outputs/adapters/$NAME"
[ -f "$P/merged/responses.jsonl" ] || $PY src/06_evaluation/probvaa/run_probvaa.py merge \
  --manifest "$P/tasks.jsonl" --worker-output "$P/worker0.jsonl" --output-dir "$P/merged"

echo "== IFEval ($NAME)"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} $PY src/06_evaluation/ifeval/run_ifeval.py \
  --model-key "$NAME" --output-dir "outputs/ifeval/$NAME" --adapter-path "outputs/adapters/$NAME"
$PY src/06_evaluation/ifeval/score_ifeval.py --input-dir "outputs/ifeval/$NAME"

echo "Done. Score the new responses with:"
echo "  $PY src/07_analysis/score_probvaa.py --responses $NAME=$P/merged/responses.jsonl"
