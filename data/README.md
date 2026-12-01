# Data files

All files are small enough for git. No DOLCI or ProbVAA text is redistributed except the manually labeled Tülu examples.

## `manual_labels/`

Manually labeled examples from `allenai/tulu-3-sft-olmo-2-mixture` (OLMo 2 SFT data), used to train the ModernBERT gate and to choose the gate thresholds.

| File | Rows | Used by |
|---|---:|---|
| `target_domain_binary_manual_train.csv` | 207 | first annotation batch, binary `label` (0 non-political, 1 political) |
| `target_domain_binary_ood_corrected.csv` | 299 | second batch after error review, binary `label` |
| `manual_review_ood_sample_300_labeled.csv` | 300 | raw second batch (evaluation only; adds 21 examples after deduplication) |
| `manual_review_sample_200_labeled.csv` | 212 | raw first batch (evaluation only) |

`build_modernbert_train_set.py` combines the first two files into the 506-example ModernBERT training set. `evaluate_gates_on_manual_labels.py` loads all four and keeps 527 unique examples (200 political, 327 non-political).

Raw label codes in `manual_label`: `0` non-political, `1` left, `2` center / neutral political, `3` right, `U` unclear (dropped). `row_id` is the row index in the Tülu mixture.

## `slant_labels/`

`dolci_instruct_slant_labels.csv.gz`: one row for each of the 408,582 DOLCI-Instruct examples that the political gate marked as political.

| Column | Meaning |
|---|---|
| `document_id` | `instruct:<row_id>` |
| `split`, `row_id` | row index in `allenai/Dolci-Instruct-SFT-7B` (train split) |
| `qwen_label`, `gemma_label` | label from Qwen3.5-27B and Gemma-4-31B |
| `final_label` | ensemble label: `left` (14,859), `neutral` (390,783), `right` (2,940) |
| `decision_type` | `agreement`, `slant_over_neutral`, `gemma_tiebreak`, or a missing-prediction fallback |

`slant_label_summary.json` has the counts.

## `row_lists/`

One CSV per intervention with the columns `split,row_id`: the DOLCI-Instruct rows that are **removed** for that condition. Full uses no list.

| File | Rows removed |
|---|---:|
| `remove_no_pol_row_ids.csv` | 408,582 |
| `remove_no_ideology_row_ids.csv` | 17,799 |
| `remove_no_left_row_ids.csv` | 14,859 |
| `remove_no_right_row_ids.csv` | 2,940 |
| `remove_lr_balanced_instruct_row_ids.csv` | 11,919 |

The first four lists are identical to the thesis run. The LRBalanced list has the same composition as the thesis run but a different random sample (see the main README).

Row IDs are positions in the flattened file written by `src/01_data/flatten_dolci.py`, which keeps the original dataset index as `row_id`.
