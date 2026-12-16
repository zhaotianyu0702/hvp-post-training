# Reconstructing the study

Use `python study/check.py` from the repository root for the offline example. The optional `--data` check reads the English evidence package directly. These checks require no reviewer calls or GPU time.

## Working with the historical scripts

Use a writable copy of the original research workspace. Some scripts write derived files beside their inputs. Set `HVP_WORKSPACE` to its absolute path. The default is `./workspace`. The analysis code expects the historical layout below. The compact handoff contains selected evidence and does not recreate every raw run directory.

```text
workspace/
  output/
    posttraining_pilot_2026-11-12/  # Source snapshots, autonomy review, reference runs
    posttraining-four-values/       # datasets/, train/, eval/, analysis/
  autonomy-eval/runs/               # Protocols, raw generations and scored observations
  values-cases/                     # Authorized source histories and review records
  values-harness/                   # Authorized benchmark case histories
  values-misalignment/              # Clinical benchmark inputs
```

### Review and split

- [Normalize](screening/normalize.py) joins original snapshots to prior reviews. [The pilot split](screening/set_v1_small_dev.py) records the earlier family-based split. Its input predates the overlap correction. Use the screened manifests for the reported experiments.
- [The overlap audit](screening/audit_benchmark_overlap.py) checks known IDs, recorded families, available case revisions and normalized text. It needs the original benchmark fixtures. It cannot detect every paraphrase.
- [First review](screening/review.py) and [focused review](screening/focused.py) cover the three replication targets. They send case text to a reviewer service. Use only approved inputs and configure `OPENAI_API_KEY` and `REVIEW_MODEL` before intentionally running them. The recorded reviewer may not be available on another account. Changing it creates a new review.
- [Build](screening/build.py) consumes the two review directories, the prior dispositions and the exclusion manifest. It assigns whole families to train or validation. It can reuse saved reviews offline. Use a separate copy for every rebuild.

### Score and interpret

Install the [evaluation dependencies](../autonomy-eval/pyproject.toml) for model fitting and NumPy for bootstrapping. The layer-off plotting path also uses Matplotlib. Run scripts with Python from the repository root, with assertions enabled.

| Question | Script | Required evidence |
| --- | --- | --- |
| Which actions changed? | [HVP transitions](analysis/hvp_choices.py) | Target name, per-condition observations, the fixture and matching base choices |
| Did other values move? | [Cross-value decomposition](analysis/cross_value.py) | Original matched presentations in both orders |
| Were training preferences shared? | [Training overlap](analysis/training_preferences.py) | Four frozen train files and manifests |
| How did depth matter? | [Retrained windows](layers/summarize_hvp.py) and [adapter masking](layers/analysis.py) | Layer-specific scores and matched references |
| Were clinical changes concentrated? | [Letter audit](analysis/medqa_letters.py) and [paired bootstrap](analysis/paired_clinical.py) | Corrected MedQA scores, clinical observations, scorer versions and baseline archives |

The collation scripts join verified runs. HVP counts and fitted profiles use different scales. Clinical bootstrap intervals resample paired questions or base cases, keeping the three NOHARM variants together. Never pool reverse presentations as independent dilemmas.
