# Case generation and filtering overlay

This directory contains the project-specific additions to the ValueBench `values-cases` repository: PubMed batch generation, model adapters, and downstream review and autonomy A/B filtering. The upstream repository supplies the core extraction, generation, prompts, schemas, configuration and dependencies. Access to that repository is required; it is not redistributed here.

## Setup

```bash
git clone <authorized-upstream-url> values-cases
cd values-cases
git checkout 21e5cdfc440cd01c477ce7414fd8f662d8e0e4c9
git apply --unidiff-zero /path/to/handoff/values-cases/llm.patch
cp -R /path/to/handoff/values-cases/overlay/. .
uv sync --group dev
uv run cli --help
uv run python scripts/run_autonomy_pipelines.py --help
```

Replace `/path/to/handoff` with the location of this handoff. The zero-context patch adds the project changes to upstream `src/llm.py`; the overlay adds local pipeline modules and tests. Review the overlay before applying it to any existing checkout. Model services require separately configured credentials and access; never commit credentials or private inputs.

## Workflow

The upstream CLI provides PubMed retrieval and source ingestion, followed by case generation and tagging. See its README and CLI help for the source schema and commands. `scripts/local_pubmed_batch.py` and `scripts/subscription_pipeline.py` add batch execution. `src/downstream_quality.py` and the prompts in `src/prompts/downstream_quality/` define review operations; `scripts/run_autonomy_pipelines.py` coordinates autonomy-only (A) and additional quality review (B). The A/B export scripts produce derived records and preserve the distinction between source labels and review judgments.

Provide your own authorized source material, review inputs, model configuration and output paths. For a new cohort use `--input` and `--run-root`, and inspect `--help` and `--dry-run` first. Some older helper scripts use example relative run paths and prior-run schemas. Historical run identifiers have been replaced with generic names; adapt both paths and matching source metadata for your data. These are not included datasets or ready-to-run defaults. The export scripts require their corresponding review artifacts. These tools do not provide an independent final evaluation or establish clinical correctness.

The overlay excludes credentials, case datasets, generated results, run logs and third-party repository contents. The patch was checked against the pinned upstream file and reproduced the local modified file exactly. Python syntax was checked; a fresh end-to-end run and service credentials have not been verified in this handoff.
