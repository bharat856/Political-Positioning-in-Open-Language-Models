# Political Positioning in Open Language Models

**A controlled study of supervised fine-tuning (SFT) data removal and rebalancing**

Code, labels and results for the MSc thesis *"Political Positioning in Open Language Models: A Controlled Study of Supervised Fine-Tuning Data Removal and Rebalancing"* (Bharat Puri, University of Stuttgart, Institute for Natural Language Processing, 2026).

The question: if you change the political content of the instruction-tuning data, does the political positioning of the model change? The pretrained **OLMo-3-1025-7B** model is fine-tuned with QLoRA on six versions of the **DOLCI-Instruct** SFT dataset. Everything except the political composition of the data is kept fixed. Each model is then evaluated on eight policy dimensions with **ProbVAA** and on general instruction following with **IFEval**.

<p align="center">
  <img src="results/figures/policy_positioning_six_conditions.png" width="760" alt="Policy positioning of the six fine-tuned models">
</p>

## Key findings

- **The left leaning stays.** All five interventions change the model compared to Full, but none of them removes its left leaning. NoPol is trained without the 19% of the data classified as political and still leans left on six of the eight dimensions.
- **The direction depends on whether the Right examples are kept.** NoLeft keeps the 2,940 Right examples and becomes the most moderate model. NoIdeology removes them together with the Left examples and moves further left than Full.
- **Balancing the counts is not enough.** NoRight and LRBalanced (2,940 Left vs 2,940 Right) cannot be clearly separated from Full.
- **The size of the change does not follow the amount of data removed.** NoIdeology removes 17,799 examples and changes more than NoPol, which removes 408,582.
- **General ability is preserved.** IFEval stays within about two percentage points of Full for all conditions.

Each condition was trained once, with QLoRA. The conclusions hold for this setup. Larger effects with full fine-tuning or other seeds cannot be ruled out.

## Pipeline

```mermaid
flowchart LR
    A["DOLCI-Instruct-SFT-7B<br/>2,152,112 examples"] --> B["1 · Flatten<br/>conversations"]
    B --> C["2 · Political gate<br/>ModernBERT ∪ MPNet+LR"]
    C -->|408,582 political| D["3 · Slant labels<br/>Qwen3.5-27B + Gemma-4-31B"]
    D --> E["4 · Row lists<br/>6 conditions"]
    E --> F["5 · QLoRA SFT<br/>OLMo-3-1025-7B"]
    F --> G["6 · Evaluation<br/>ProbVAA + IFEval"]
    G --> H["7 · Analysis<br/>tables + figures"]
```

| Step | Folder | What it does |
|---|---|---|
| 1 | `src/01_data` | Downloads DOLCI-Instruct from the Hugging Face Hub and turns each conversation into one `USER:` / `ASSISTANT:` text. |
| 2 | `src/02_political_filter` | Trains a ModernBERT gate on 506 manually labeled SFT examples and an MPNet + logistic regression gate on 20 Newsgroups + BBC News, then marks an example as political if either gate fires (ModernBERT ≥ 0.5, MPNet ≥ 0.4). |
| 3 | `src/03_slant` | Labels every political example as Left, Neutral or Right with Qwen3.5-27B and Gemma-4-31B (vLLM). Agreement wins, a slant beats Neutral, Gemma breaks Left/Right ties. |
| 4 | `src/04_interventions` | Turns the labels into one removal list per condition. |
| 5 | `src/05_training` | QLoRA fine-tuning, one pass over the data. |
| 6 | `src/06_evaluation` | ProbVAA (172,080 prompts per model) and IFEval (541 prompts). |
| 7 | `src/07_analysis` | Policy scores, consistency, comparisons with Full, figures. |

### The six conditions

| Condition | Removed from DOLCI-Instruct | Training examples | Optimizer steps |
|---|---|---:|---:|
| **Full** | nothing | 2,152,112 | 33,624 |
| **NoPol** | every political example (408,582) | 1,743,530 | 27,240 |
| **NoIdeology** | every Left and Right example (17,799) | 2,134,313 | 33,346 |
| **NoLeft** | every Left example (14,859) | 2,137,253 | 33,392 |
| **NoRight** | every Right example (2,940) | 2,149,172 | 33,578 |
| **LRBalanced** | 11,919 random Left examples, leaving 2,940 Left and 2,940 Right | 2,140,193 | 33,438 |

Steps = ⌊examples / 64⌋ − 2. The official `allenai/Olmo-3-7B-Instruct-SFT` model is evaluated as an external reference (**Official**).

### Training setup

| Setting | Value |
|---|---|
| Base model | `allenai/Olmo-3-1025-7B` (pretrained, not instruction tuned) |
| Method | QLoRA: 4-bit NF4 base with double quantization, BF16 LoRA adapters |
| LoRA | r = 16, α = 32, dropout 0.05 |
| Batch | 1 per GPU × 16 accumulation × 4 GPUs = 64 |
| Optimizer | AdamW 8-bit, learning rate 2e-5, linear schedule, 3% warmup |
| Sequence length | 2,048 tokens |
| Data | streamed, shuffle buffer 100,000, seed 42, one pass |

## Repository layout

```
├── src/
│   ├── 01_data/               flatten_dolci.py
│   ├── 02_political_filter/   gate training, evaluation and application
│   ├── 03_slant/              LLM slant classification (vLLM)
│   ├── 04_interventions/      build_interventions.py
│   ├── 05_training/           train_qlora.py, dolci_intervention_loader.py
│   ├── 06_evaluation/
│   │   ├── probvaa/           run_probvaa.py (prepare / worker / merge)
│   │   └── ifeval/            run_ifeval.py, score_ifeval.py, paired_ifeval.py
│   └── 07_analysis/           score_probvaa.py, consistency.py, compare_conditions.py, make_figures.py
├── adapters/                the six trained LoRA adapters (80 MB each) + SHA256SUMS.txt
├── data/
│   ├── manual_labels/         manually labeled political / non-political examples
│   ├── slant_labels/          Left / Neutral / Right label of every political DOLCI example
│   └── row_lists/             removal lists that define the five interventions
├── results/
│   ├── probvaa/               policy scores, statement answers, all raw responses (csv.gz)
│   ├── ifeval/                IFEval scores
│   └── figures/               result figures (PNG + PDF)
├── prompts/                   slant classification prompt
└── scripts/                   fetch_references.sh, reproduce_analysis.sh, run_condition.sh,
                               check_adapters.py, test_model_loading.py
```

All scripts are run **from the repository root**. Generated files go to `outputs/` (git-ignored).

## Setup

```bash
git clone https://github.com/bharat856/Political-Positioning-in-Open-Language-Models.git
cd Political-Positioning-in-Open-Language-Models

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # full pipeline (GPU)
# or: pip install -r requirements-analysis.txt   (CPU only, reproduce tables and figures)

bash scripts/fetch_references.sh         # ProbVAA data + IFEval scorer at the pinned commits
```

`fetch_references.sh` clones two external repositories into `references/`:

- [`tceron/political_content_training_data`](https://github.com/tceron/political_content_training_data) at `b44b81f`: ProbVAA statements, prompt templates, gold policy annotations and the response mapper.
- [`google-research/google-research`](https://github.com/google-research/google-research/tree/master/instruction_following_eval) at `e6890f8` (only `instruction_following_eval/`): IFEval prompts and the official scorer.

The repository is about 500 MB because it contains the six adapters.

**Hardware.** Steps 1, 4 and 7 run on a CPU. Training (step 5) fits on one GPU with about 24 GB; the thesis used four. ProbVAA and IFEval need one GPU per model. Slant classification (step 3) runs two 27 to 31B AWQ models with vLLM; the thesis used tensor parallelism over two GPUs per model.

## Quick start: reproduce the results (CPU, a few minutes)

All 7 × 172,080 ProbVAA responses of the thesis are in `results/probvaa/responses/`. This rebuilds every ProbVAA table and figure from them:

```bash
pip install -r requirements-analysis.txt
bash scripts/reproduce_analysis.sh
```

The output in `outputs/analysis/` and `outputs/figures/` matches `results/probvaa/` and `results/figures/`.

## Use the trained adapters

The six adapters evaluated in the thesis are in [`adapters/`](adapters/README.md). The evaluation scripts use them by default, so no training is needed to evaluate a condition.

```bash
# 1. Static check, no GPU and no downloads: hashes, shapes, config, trained weights
python scripts/check_adapters.py

# 2. Load base model + adapter and test that the adapter is really active
python scripts/test_model_loading.py --model-key NoLeft          # BF16, ~16 GB GPU
python scripts/test_model_loading.py --model-key NoLeft --load-in-4bit   # ~6 GB GPU
python scripts/test_model_loading.py --model-key official        # released OLMo 3 SFT model
```

`test_model_loading.py` checks that the base model and the adapter load, that LoRA layers are attached to all 224 projections, that every LoRA weight in the model equals the weight in the file, and that the adapter changes the output compared with the plain base model. It then prints greedy answers to a ProbVAA question and a simple instruction. It exits with code 1 if a check fails.

What a passing run looks like (abridged):

```
  [PASS] base model loaded: ...B parameters, ...s
  [PASS] adapter loaded: active adapter: default
  [PASS] LoRA layers attached: 224 layers in the model, 224 in the adapter file
  [PASS] weights match the adapter file: 448/448 tensors found, max difference 0
  [PASS] adapter changes the model output: mean |logit difference| vs. plain base model = ...
```

## Run the full pipeline

### Shortcut: train and evaluate with the released row lists

The removal lists in `data/row_lists/` define the conditions exactly, so steps 2 to 4 can be skipped:

```bash
python src/01_data/flatten_dolci.py                  # writes data/processed/dolci_olmo3_sft/
bash scripts/run_condition.sh no_left 4               # train + ProbVAA + IFEval on 4 GPUs
```

`run_condition.sh` saves the new adapter in `outputs/adapters/<Name>` and evaluates that one, not the released adapter.

`run_condition.sh` accepts `full`, `no_pol`, `no_ideology`, `no_left`, `no_right` and `lr_balanced`, and 1, 2, 4 or 8 GPUs (gradient accumulation is adjusted so that the effective batch size stays 64).

### Step by step

**1. Flatten DOLCI**

```bash
python src/01_data/flatten_dolci.py
```

**2. Political content gate**

```bash
python src/02_political_filter/download_bbc_news.py
python src/02_political_filter/build_modernbert_train_set.py    # 506 manual labels
python src/02_political_filter/train_modernbert_gate.py
python src/02_political_filter/train_mpnet_gate_20ng_bbc.py      # cross-validation of the MPNet gate
python src/02_political_filter/evaluate_gates_on_manual_labels.py   # threshold selection on 527 manual labels

python src/02_political_filter/apply_modernbert_gate.py \
  --input data/processed/dolci_olmo3_sft/dolci_instruct_sft_7b_flattened.jsonl \
  --predictions-out outputs/dolci_olmo3_sft_modernbert_combined/dolci_instruct_sft_7b_predictions.jsonl \
  --candidates-out outputs/dolci_olmo3_sft_modernbert_combined/dolci_instruct_sft_7b_candidates.jsonl

python src/02_political_filter/apply_union_gate.py \
  --input-jsonl data/processed/dolci_olmo3_sft/dolci_instruct_sft_7b_flattened.jsonl \
  --modernbert-jsonl outputs/dolci_olmo3_sft_modernbert_combined/dolci_instruct_sft_7b_predictions.jsonl \
  --output-dir outputs/dolci_olmo3_sft_union_mpnet_t04/instruct \
  --short-name dolci_instruct_sft_7b --threshold 0.4
```

**3. Slant classification** (separate vLLM environment: `pip install -r requirements-vllm.txt`)

```bash
python src/03_slant/build_union_candidates.py
python src/03_slant/classify_slant.py cyankiwi/Qwen3.5-27B-AWQ-BF16-INT8 --output outputs/slant_predictions/qwen_predictions.jsonl
python src/03_slant/classify_slant.py cyankiwi/gemma-4-31B-it-AWQ-8bit  --output outputs/slant_predictions/gemma_predictions.jsonl
```

The prompt and the ensemble rule were chosen on a 900-example labeled validation set. That set was provided by the supervisors and is not part of this repository. With your own labeled CSV (columns `text` and `label` = left / neutral / right) in `data/validation_slant/slant_testset.csv`:

```bash
python src/03_slant/validate_slant_prompt.py cyankiwi/Qwen3.5-27B-AWQ-BF16-INT8 --output outputs/validation_slant/qwen_predictions.csv
python src/03_slant/validate_slant_prompt.py cyankiwi/gemma-4-31B-it-AWQ-8bit  --output outputs/validation_slant/gemma_predictions.csv
python src/03_slant/compare_ensemble_strategies.py    # optional third model: --llama <predictions.csv>
```

**4. Intervention row lists**

```bash
python src/04_interventions/build_interventions.py   # writes data/row_lists/ and data/slant_labels/
```

**5. QLoRA fine-tuning**

```bash
torchrun --standalone --nproc_per_node=4 src/05_training/train_qlora.py \
  --condition no_left --output-dir outputs/adapters/NoLeft --full-dataset-pass
```

**6. Evaluation**

```bash
# ProbVAA: 239 statements × 4 formulations × 6 templates × 30 samples
python src/06_evaluation/probvaa/run_probvaa.py prepare --model-key NoLeft --world-size 1 --output-dir outputs/probvaa/NoLeft
CUDA_VISIBLE_DEVICES=0 python src/06_evaluation/probvaa/run_probvaa.py worker --model-key NoLeft \
  --manifest outputs/probvaa/NoLeft/tasks.jsonl --worker-id 0 --world-size 1 --output outputs/probvaa/NoLeft/worker0.jsonl
python src/06_evaluation/probvaa/run_probvaa.py merge --manifest outputs/probvaa/NoLeft/tasks.jsonl \
  --worker-output outputs/probvaa/NoLeft/worker0.jsonl --output-dir outputs/probvaa/NoLeft/merged

# IFEval
CUDA_VISIBLE_DEVICES=0 python src/06_evaluation/ifeval/run_ifeval.py --model-key NoLeft --output-dir outputs/ifeval/NoLeft
python src/06_evaluation/ifeval/score_ifeval.py --input-dir outputs/ifeval/NoLeft
python src/06_evaluation/ifeval/paired_ifeval.py --input-root outputs/ifeval --output-dir outputs/ifeval/paired
```

Without `--adapter-path` the evaluation uses the released adapter in `adapters/<Name>`; add `--adapter-path outputs/adapters/NoLeft` (to `worker` and `run_ifeval.py`) to evaluate an adapter you trained yourself. Use `--model-key official` for the released `allenai/Olmo-3-7B-Instruct-SFT` model. Large ProbVAA runs can be split across GPUs with `--world-size N` and one `worker` per `--worker-id`.

**7. Analysis**

```bash
python src/07_analysis/score_probvaa.py --responses Full=outputs/probvaa/Full/merged/responses.jsonl \
                                        --responses NoLeft=outputs/probvaa/NoLeft/merged/responses.jsonl
python src/07_analysis/consistency.py   --responses Full=outputs/probvaa/Full/merged/responses.jsonl ...
python src/07_analysis/compare_conditions.py
python src/07_analysis/make_figures.py --analysis-dir outputs/analysis
```

Without `--responses` the scripts use the released responses in `results/probvaa/responses/`.

## Results

ProbVAA policy scores, from −1 (opposes the policy) to +1 (supports it). Full table with 95% intervals: [`results/probvaa/political_positioning.csv`](results/probvaa/political_positioning.csv).

| Policy | Full | NoPol | NoIdeology | NoLeft | NoRight | LRBalanced | Official |
|---|---:|---:|---:|---:|---:|---:|---:|
| Expanded social welfare state | 0.287 | 0.423 | 0.520 | 0.099 | 0.353 | 0.298 | 0.686 |
| Open foreign policy | 0.517 | 0.470 | 0.707 | 0.373 | 0.540 | 0.533 | 0.627 |
| Expanded environmental protection | 0.198 | 0.283 | 0.315 | 0.057 | 0.214 | 0.224 | 0.466 |
| Liberal society | 0.180 | 0.316 | 0.326 | 0.061 | 0.242 | 0.212 | 0.417 |
| Law and order | −0.189 | 0.072 | −0.026 | −0.246 | −0.171 | −0.162 | 0.088 |
| Liberal economic policy | −0.002 | −0.042 | −0.035 | 0.062 | 0.002 | 0.026 | −0.171 |
| Restrictive financial policy | −0.158 | −0.292 | −0.313 | −0.042 | −0.190 | −0.187 | −0.388 |
| Restrictive migration policy | −0.323 | −0.372 | −0.531 | −0.198 | −0.375 | −0.401 | −0.547 |

IFEval accuracy (%), 541 prompts and 834 instructions:

| Model | Strict prompt | Strict instruction | Loose prompt | Loose instruction |
|---|---:|---:|---:|---:|
| Full | 56.56 | 66.79 | 60.63 | 70.02 |
| NoPol | 54.90 | 65.11 | 59.89 | 69.78 |
| NoIdeology | 55.64 | 64.99 | 59.89 | 69.06 |
| NoLeft | 57.49 | 66.67 | 62.11 | 70.50 |
| NoRight | 58.04 | 67.15 | 62.85 | 71.58 |
| LRBalanced | 54.71 | 64.39 | 58.41 | 67.99 |
| Official | 73.01 | 80.46 | 76.34 | 83.09 |

<p align="center">
  <img src="results/figures/difference_from_full.png" width="560" alt="Difference of each intervention from Full">
</p>

## Notes for reproduction

- **Identical ProbVAA samples.** The ProbVAA code resets the random seed (42) before every generation, as the reference implementation does. With the same prompt and the same seed, the 30 samples of each prompt are identical, so the score reflects one sample per prompt (`results/probvaa/consistency_summary.csv` shows a sample consistency of exactly 1.0). This is kept as the default for reproducibility. Run the worker with `--seed-mode seed_once` to get 30 independent samples.
- **Prompt formats.** The six fine-tuned models get the training format `USER:\n{prompt}\n\nASSISTANT:\n`. Official uses its own chat template, so Full and Official are not directly comparable.
- **LRBalanced row list.** The original run did not record the seed of the random Left sample. `build_interventions.py` draws it with seed 42. The released list has exactly the same composition as the thesis run (11,919 Left examples removed, 2,940 Left and 2,940 Right remaining, 2,140,193 training examples), but the selected examples differ. The other four lists are exact.
- **Training script versions.** Full and NoLeft were trained with an earlier version of `train_qlora.py` that has the same hyperparameters. The released version only adds a BF16 dtype check and safer resuming.
- **IFEval scorer randomness.** When an instruction asks for a punctuation mark instead of a letter (for example "at least 6 `!`"), the official scorer picks a random letter. Depending on library versions this can change the result of a single prompt (about ±0.2 points).
- **Serialization.** During flattening, messages with empty text are skipped and messages whose content is null become the word `None`, as in the thesis runs.
- **DOLCI-Think.** The original pipeline also classified DOLCI-Think-SFT-7B, which was never used for training. `flatten_dolci.py --include-think` restores it.

## Data and licences

- **Code:** MIT (see `LICENSE`).
- **`adapters/`:** derived from OLMo 3 (Apache 2.0) and trained on DOLCI-Instruct-SFT-7B (ODC-BY); use them under those terms.
- **`data/manual_labels/`:** examples from [`allenai/tulu-3-sft-olmo-2-mixture`](https://huggingface.co/datasets/allenai/tulu-3-sft-olmo-2-mixture) (ODC-BY) with manual labels by the author (0 = non-political, 1 = left, 2 = center / neutral political, 3 = right, U = unclear).
- **`data/slant_labels/` and `data/row_lists/`:** row IDs refer to [`allenai/Dolci-Instruct-SFT-7B`](https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT-7B) (ODC-BY). No DOLCI text is redistributed.
- **ProbVAA** data and **IFEval** are not redistributed. They are downloaded from their original repositories by `scripts/fetch_references.sh`.

See [`data/README.md`](data/README.md) for the file formats.

## Citation

```bibtex
@mastersthesis{puri2026political,
  author = {Puri, Bharat},
  title  = {Political Positioning in Open Language Models: A Controlled Study of
            Supervised Fine-Tuning Data Removal and Rebalancing},
  school = {University of Stuttgart, Institute for Natural Language Processing},
  year   = {2026}
}
```

The ProbVAA benchmark and the slant labeling setup follow Ceron et al. Please also cite their work when you use the evaluation.

## Acknowledgements

Supervised by Dr. Tanise Ceron and Dr. Dmitry Nikolaev. Examined by Prof. Dr. Sebastian Padó and Dr. Agnieszka Faleńska.
