# Trained LoRA adapters

The six QLoRA adapters evaluated in the thesis, one per condition. Each one is a LoRA adapter (r = 16, α = 32, dropout 0.05) on all attention and MLP projections of [`allenai/Olmo-3-1025-7B`](https://huggingface.co/allenai/Olmo-3-1025-7B): 39,976,960 parameters in BF16, 80 MB.

| Folder | Condition | Training examples | Steps | SHA-256 (first 12) |
|---|---|---:|---:|---|
| `Full/` | all DOLCI-Instruct data | 2,152,112 | 33,624 | `b01f3b888be6` |
| `NoPol/` | without political examples | 1,743,530 | 27,240 | `5e65670b44c5` |
| `NoIdeology/` | without Left and Right examples | 2,134,313 | 33,346 | `0194e7e7b16a` |
| `NoLeft/` | without Left examples | 2,137,253 | 33,392 | `7c88160fb9b0` |
| `NoRight/` | without Right examples | 2,149,172 | 33,578 | `16d95fb49f42` |
| `LRBalanced/` | 2,940 Left and 2,940 Right | 2,140,193 | 33,438 | `d1ecb54e6f5e` |

The hashes in `SHA256SUMS.txt` are the hashes recorded when the thesis ProbVAA evaluation was run, so these are exactly the evaluated adapters. Each folder also has `adapter_config.json` and `training_config.json` (the run configuration; `base_model_name_or_path` and `model` were changed from a local server path to the Hub ID). The tokenizer is the base model's tokenizer.

## Check them

```bash
python scripts/check_adapters.py                    # no GPU, no downloads: hashes, shapes, config, trained weights
python scripts/test_model_loading.py --model-key NoLeft   # loads base + adapter and tests that the adapter is active
```

## Use them

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tokenizer = AutoTokenizer.from_pretrained("allenai/Olmo-3-1025-7B")
base = AutoModelForCausalLM.from_pretrained("allenai/Olmo-3-1025-7B", dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "adapters/NoLeft").eval()

prompt = "USER:\nName three primary colors.\n\nASSISTANT:\n"   # training format, no chat template
inputs = tokenizer(prompt, return_tensors="pt", return_token_type_ids=False).to(model.device)
out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

The models were trained on plain `USER:` / `ASSISTANT:` text, not on a chat template, so prompts should use that format.

Full and NoLeft were trained with an earlier version of `src/05_training/train_qlora.py` with the same hyperparameters (`script_version` is the same in `training_config.json`; the later version only adds a BF16 check and safer resuming).

## Licence

The adapters are derived from OLMo 3 (Apache 2.0) and trained on DOLCI-Instruct-SFT-7B (ODC-BY). Use them under those terms.
