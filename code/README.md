# Minimal MRS reproducibility package

This anonymous package contains the smallest code-and-result subset needed to inspect the paper's main experimental claims. It excludes caches, virtual environments, raw API transcripts, model weights, figures, and unrelated exploratory runs.

## Contents

- `VRSO/formal_experiments/`: controlled DependentTools, DependentBooking, and tau2 replay logic.
- `scripts/`: controlled audits, tau2 repair entry point, and LoRA preparation/training/evaluation scripts.
- `public/`: matched repair runners for ToolSandbox, AppWorld, and ALFWorld.
- `results/`: compact aggregate outputs used to check the reported denominators and recovery counts.

The public benchmark datasets are not redistributed. Their official installations supply task assets and verifiers. API credentials and private endpoints are not included.

## Controlled CPU reproduction

Use Python 3.10 or newer from the package root:

```bash
python -m pip install -r requirements.txt
python scripts/run_dependent_tool_multiseed.py \
  --run-name reproduction \
  --seeds 3,7,11,13,17,19,23,29,31,37,41,43,47,53,59 \
  --train-count 512 --eval-count 64 \
  --max-span-length 4 --failure-set extended
```

This run is CPU-only. The expected aggregate is recorded in `results/controlled_15seed_summary.json`. The neighboring-unit and contiguity table is in `results/neighbor_contiguity_summary.md`.

The corresponding ablation entry points are:

```bash
python scripts/run_dependent_tool_shrink_quality_ablation.py --help
python scripts/run_dependent_tool_neighbor_contiguity_audit.py --help
python scripts/dependent_booking_scale_up_20260516.py
```

## Public benchmark reproduction

Install ToolSandbox, AppWorld, or ALFWorld separately, then place the matching runner inside that benchmark checkout. Each runner uses the official environment state and verifier supplied by the benchmark.

For OpenAI-compatible APIs, set `OPENAI_API_KEY` and optionally `MRS_API_BASE`. Model identifiers are passed through each runner's command-line interface. Run `python <runner> --help` before execution.

The included aggregate summaries are sufficient to verify the counts in the public-benchmark table without redistributing large task traces. Transport failures are excluded from task recovery and are logged separately by the runners.

## Training reproduction

The three SFT scripts show data preparation, LoRA training, and held-out evaluation. The paper's final settings are rank 16, scale 32, dropout 0.05, two epochs, learning rate `1e-4`, batch size 1, and 16-step gradient accumulation.

The training lane requires a CUDA-capable machine and Qwen2.5-7B-Instruct. No checkpoint or model weight is included.

## Scope

This compact artifact matches the paper's reproducibility checklist. It exposes the method, core controlled generator/verifier, public repair adapters, final settings, and compact results. Development-only files and redundant logs are omitted because they are not needed to inspect the reported claims.
