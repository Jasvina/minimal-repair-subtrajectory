# Reproducibility Guide

This guide maps the paper's claims to the smallest runnable or auditable
artifact included in the repository.

## Controlled DependentTools audit

Requirements: Python 3.10+, CPU only.

```bash
python -m pip install -r code/requirements.txt
cd code
python scripts/run_dependent_tool_multiseed.py \
  --run-name reproduction \
  --seeds 3,7,11,13,17,19,23,29,31,37,41,43,47,53,59 \
  --train-count 512 --eval-count 64 \
  --max-span-length 4 --failure-set extended
```

This produces the fresh 960-failure audit used in Tables 2–3. Compare it with
`code/results/controlled_15seed_summary.json`.

Related structural audits:

```bash
cd code
python scripts/run_dependent_tool_shrink_quality_ablation.py --help
python scripts/run_dependent_tool_neighbor_contiguity_audit.py --help
```

## DependentBooking

```bash
cd code
python scripts/dependent_booking_scale_up_20260516.py
```

The aggregate is in `code/results/dependent_booking_summary.json`.

## tau2 strict replay

Install the official tau2 benchmark separately, then inspect:

```bash
cd code
python scripts/run_tau2_repair_search.py --help
```

The integration layer is under
`code/VRSO/formal_experiments/benchmarks/tau2/`.

## Public executable environments

ToolSandbox, AppWorld, and ALFWorld must be installed from their official
distributions. Their adapters are under `code/public/` and use the official
environment state or verifier.

For OpenAI-compatible endpoints, provide credentials through the process
environment only:

```bash
export OPENAI_API_KEY="..."
export MRS_API_BASE="https://your-compatible-endpoint/v1"  # optional
```

Never commit credentials. Run each adapter with `--help` before execution.
Compact results are stored under `code/results/`.

## LoRA supervision comparison

Requirements: CUDA-capable machine and Qwen2.5-7B-Instruct.

```bash
cd code
python scripts/prepare_sft_repair_data_20260514.py --help
python scripts/train_sft_repair_lora_20260514.py --help
python scripts/eval_sft_repair_20260514.py --help
```

Final matched settings: LoRA rank 16, scale 32, dropout 0.05, two epochs,
learning rate `1e-4`, batch size 1, and 16-step gradient accumulation.

## Artifact boundary

The repository includes method-specific code, deterministic controlled
generators, public adapters, final settings, and compact aggregates. It excludes
API transcripts, credentials, model weights, third-party benchmark packages,
virtual environments, and development caches.

## LaTeX artifacts

Compile the paper from `paper/source/`, where its figures and bibliography are
already arranged using the paths referenced by `main.tex`. Compile the
technical supplement from `supplement/`; the official AAAI 2027 style file is
included beside the single supplement source.
