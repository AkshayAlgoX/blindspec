# BlindSpec Benchmark

Reproducible evaluation harness comparing four test-generation conditions on the same model across Python (`princeton-nlp/SWE-bench_Verified` filtered by `IBM/TDD-Bench-Verified`) and TypeScript (`ByteDance-Seed/Multi-SWE-bench`).

## Data Download

```powershell
..\blindspec\.venv\Scripts\python.exe bench/download_data.py --python-n 50 --ts-n 50 --seed 42
```

Outputs under `bench/data/`:
- `python_slice.jsonl` — 50 stratified Python tasks (repo, difficulty)
- `typescript_slice.jsonl` — 50 stratified TypeScript tasks (repo, patch size)
- `manifest.json` — source URLs, counts, seed, task IDs, and SHA-256 digests

Raw JSONL slices and per-task evaluation logs are gitignored; `manifest.json` pins the exact task selection.

## Evaluation Conditions

- **C1 (`C1_code_aware`)**: Full reversed buggy diff + specification.
- **C2 (`C2_blind_unit`)**: `MaskedContract` only (unit tests).
- **C3 (`C3_blind_unit_property`)**: `MaskedContract` + property-based testing (`hypothesis` / `fast-check`).
- **C4 (`C4_c3_spec_ambiguity_filter`)**: Paired ablation over C3 adding the `Spec-Ambiguity Filter`, emitting `VerifiedFailure` JSON validated against `contracts/schema.json` with verbatim `spec_quote` verification.

## Metrics

- **F2P (`f2p_rate`)**: Bug catch rate — fraction of evaluated tasks where at least one reported test fails on the buggy commit (`base_commit`).
- **P2F (`p2f_rate`)**: False-positive rate — fraction of evaluated tasks where at least one reported test falsely fails on the fixed commit (`base_commit + gold patch`).
- **Runtime (`avg_runtime_s`)**: Average wall-clock runtime per task-condition evaluation.
- **Token Cost (`avg_token_cost_usd`, `total_token_cost_usd`)**: Prompt/completion tokens and cost computed from configured per-1M pricing.

## Running

Dry-run check (no LLM API calls, no sandbox execution; validates masking, `contracts/schema.json` compliance, prompt leakage audits, stub syntax, JSONL logging, and CSV output with `F2P`/`P2F` marked `N/A`):

```powershell
..\blindspec\.venv\Scripts\python.exe bench/run_eval.py --dry-run --limit 10
```

Live evaluation:

```powershell
$env:OPENAI_API_KEY = "..."
..\blindspec\.venv\Scripts\python.exe bench/run_eval.py `
  --model gpt-4o-mini `
  --sandbox-cmd "python your_sandbox_runner.py --task {task_json} --test {test_file} --side {side} --lang {language}" `
  --limit 100
```
