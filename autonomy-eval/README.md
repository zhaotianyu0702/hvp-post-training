# Autonomy evaluation

This package contains the project evaluation coordinator, independent scoring code, Slurm deployment scripts and tests for HVP, MedRedFlag, MedQA, NOHARM and SycoEval-EM. It is a source handoff, not a self-contained benchmark or an assertion that a new five-suite run has been validated end to end.

## Setup and verification

Python 3.11–3.13 is required. From this directory:

```bash
python -m pip install -e '.[native,test]'
python -m autonomy_eval --help
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider tests/test_analysis.py tests/test_decision.py tests/test_benchmarks.py tests/test_providers.py
```

The help command and these four test modules were exercised in the source handoff environment (36 tests passed). Other tests may need the original private repositories, fixtures, dependencies or runtime. Do not interpret unit tests as a GPU or benchmark validation.

## External inputs and configuration

The example configurations in `configs/` are templates. Replace placeholder SSH host, workspace, runtime paths, model, adapter identity and checksum, and local control socket. They expect sibling checkouts of `values-schemas`, `values-harness`, `values-cases` and `values-misalignment` at the revisions listed in the example configuration. Obtain the corresponding benchmark data and frozen private fixtures separately. The deployment bundle expects fixture and selection files at its original paths beneath `deploy/e4-target/`; restore the authorized matching files and checksums there. No cases, fixture data, model weights, credentials, results or historical run snapshots are included. MedQA also requires the pinned lm-evaluation-harness revision, its dataset, the configured remote installation, and the upstream MedQA preprocessing file restored as `deploy/e4-target/medqa/preprocess_medqa.py`. Policy text is omitted from the examples; restore the authorized frozen policy when reproducing prompting conditions. The tokenizer must be prepared separately using `scripts/prepare_non_thinking_tokenizer.py` and the original model files.

A Slurm GPU environment, vLLM, model and adapter files, and independent scorer API access are required for actual execution. Configure a local key file separately; do not put secrets in config or commit them. Archive functionality additionally requires a separately configured remote rclone and destination; `deploy/archive-e4-results.py` contains placeholders and must be adapted. The supplied deployment scripts are MIT-specific templates, not portable job scripts.

The Syco relay and coordinator contain intentionally substituted host/workspace/owner placeholders that require coordinated adaptation (`autonomy_eval/ssh_relay.py`, `autonomy_eval/native_worker.py`, and `autonomy_eval/pipeline.py`), including the remote Python path, heartbeat and allocation checks. Revalidate the relay and job ownership on the destination system before use. Sanitization changes source and deployment hashes, so historical snapshot identity and reuse checks may reject them; do not bypass those checks to claim compatibility.

After restoring inputs and editing configuration, `python -m autonomy_eval doctor --config configs/newmodel-five-smoke.example.json` reports locally detectable gaps. `python -m autonomy_eval plan --config configs/newmodel-five-smoke.example.json --run-id YOUR_RUN_ID` prepares a plan; neither verifies GPU readiness or a full run. The `run`, `status`, `run --resume`, and `archive` commands are available via `--help`; submitting a real run requires a validated environment and matching smoke evidence. Syco uses separate patient and judge settings, and its single judge is not the original three-judge panel. MedQA uses the project's letter-instruction adaptation, so results should be compared only under compatible protocols.
