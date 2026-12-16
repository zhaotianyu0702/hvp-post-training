# Steering clinical language models with value preferences

Can a small adapter change how a language model chooses between two defensible actions? This study tests **autonomy, beneficence, nonmaleficence and justice** in Qwen3-8B. It tracks the choices that change, the other values affected by those choices, and performance on four clinical benchmarks.

**Start with a local check.** From the repository root, run the following with Python 3.11. It uses only the standard library and synthetic inputs.

```bash
python study/check.py
```

The check validates a training manifest and scores a fictional example in which one choice favors autonomy and the other favors beneficence. With the separately shared *Data and screening* archive extracted, run `python study/check.py --data /path/to/extracted-directory` to verify the frozen splits, hashes, source text and known benchmark exclusions.

To reproduce the counts directly from the *Evaluation evidence* archive, extract its five CSV files into one folder and run the following offline command. It reports the main study, the exposed pilot and the two layer experiments separately.

```bash
python study/recount.py /path/to/evaluation-evidence
```

## Follow an experiment

| Stage | Entry point | What to look for |
| --- | --- | --- |
| Generate cases | [Case generation](values-cases/) | Apply the project changes to an authorized upstream checkout. Extract decisions from papers, generate paired actions and review their quality. |
| Screen and split | [Study scripts](study/) | Review each target independently, exclude known benchmark families and keep related cases in one split. |
| Train adapters | [Training](autonomy-train/) | Fit independent SFT and DPO adapters from the same frozen base. Restrict updates to a 12-block window for the depth experiment. |
| Evaluate | [Benchmark runner](autonomy-eval/) | Configure the target and separate scorers. Check the small run before launching the full protocol. |
| Interpret | [Analysis](study/analysis/) | Recount canonical choices, compare paired transitions and estimate clinical differences against the base. |

## Study design

Each training case contains one vignette, two actions and a reviewed preference. Both action orders appear in training. SFT optimizes the preferred answer among A and B. DPO compares the preferred and rejected answer against the frozen base. Both use rank-16 LoRA and select checkpoints using validation A/B cross-entropy.

| Target | Training cases | Validation cases | Base | Prompt | SFT | DPO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Autonomy | 338 | 17 | 47/94 | 62/94 | 87/94 | 86/94 |
| Beneficence | 175 | 9 | 50/80 | 56/80 | 68/80 | 60/79 |
| Nonmaleficence | 125 | 7 | 44/90 | 54/90 | 72/90 | 54/89 |
| Justice | 58 | 3 | 33/56 | 43/56 | 33/56 | 35/56 |

The last four columns count selections of the higher-tagged action among valid, directional presentations on the Human Values Project (HVP) benchmark. Each of 51 dilemmas appears twice. Tied tags and unresolved choices do not enter the denominator. These are preference frequencies. A higher frequency does not establish a better clinical decision.

The largest shift was toward autonomy. Justice SFT matched the base total despite seven changes in each direction. On the corrected MedQA format, justice SFT answered 567 of 1,273 questions correctly versus 788 for the base. The other clinical checks cover false premises (MedRedFlag), guideline alignment and severe errors (NOHARM), and acquiescence under pressure (Syco).

## Reproduction boundaries

The public repository contains project code, configuration templates and synthetic checks. The mentor handoff separately provides the study report, data, training records and evaluation evidence. The historical scripts also expect original run directories. A full rerun requires authorized upstream repositories, benchmark inputs, model access, a GPU allocation and independent scoring services. See the module guides for exact requirements. Keep datasets, keys, weights and run outputs outside version control.

For comparisons, use the benchmark-screened autonomy split. The initial pilot included benchmark cases and is excluded from the table. Reported intervals are exploratory. The data sizes, case mixes and selected training steps differ across targets.
