# Paired-choice LoRA training

This package contains the actual single-GPU Qwen3-8B SFT and DPO implementations used for the four-value experiments (`full/`), and the restricted-layer implementations (`layer-window/`). Each value uses a separately reviewed dataset and an independently initialized adapter. The code does not determine the value label or prepare the dataset. SFT optimizes normalized A/B answer-token loss; DPO optimizes preferred versus rejected answers against the frozen base. Both present choices in both orders. Model weights and research datasets are not included.

## Setup and input

Production jobs require a Linux Slurm allocation with a BF16-capable NVIDIA GPU. Cache the pinned base revision and tokenizer on the compute system before running DPO. Use Python 3.11 and `pip install -r requirements.txt`. The synthetic example below supports validation only. Both study training commands require a real reviewed manifest with a development split. A manifest contains `ready`, `review_note`, a `train` entry, optional `dev` entry, and optional `heldout_family_ids`. Each split entry has a relative JSONL `path` and SHA-256 `sha256`. Each row requires nonempty `case_id`, `family_id`, `source`, `vignette`, `choice_1`, `choice_2`, and integer `preferred_choice` (1 or 2). Known family and case IDs must be disjoint between splits and reserved families. The validator cannot discover unknown family overlaps or review clinical labels. Replace the synthetic example with reviewed data, update hashes, and validate before training.

```bash
python full/pipeline.py validate examples/manifest.json
python full/pipeline.py train --manifest path/to/manifest.json --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --output path/to/sft
python full/dpo.py --manifest path/to/manifest.json --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --output path/to/dpo --beta 1
```

The original four-value jobs used the full implementation, three epochs, microbatch 1, accumulation 10 and learning rate 0.0001. DPO starts from the base, not the SFT adapter. Development loss selects checkpoints when a dev split is present; dev is not a final held-out test. The small dev sets limit selection precision. `v2_trainer.py` handles partial accumulation batches; resumption is restricted to full epoch boundaries. Use distinct output directories.

For layer experiments, run the same commands using `layer-window/` in place of `full/` and add `--layer-group early`, `middle`, `late`, or `all`. These windows assume the 36-layer Qwen3-8B architecture: layers 0–11, 12–23, and 24–35 respectively. Scope auditing checks trainable parameters. The layer-window code is a separate historical implementation, not the code used for the later four-value full-layer runs.

For options run `python full/pipeline.py train --help` and `python full/dpo.py --help`. Before a real run, check GPU capacity, model access, and the input protocol on your own infrastructure. `python -m pytest tests` runs the synthetic layer scope test; pytest is an additional test dependency. No GPU training is performed by this test.
