# Minimal Repair Subtrajectory (MRS)

Code and data for the paper:

> **Minimal Repair Subtrajectories: A Verifier-Certified Recovery Unit for Long-Horizon Agent Tasks**
>
> Anonymous Authors — EMNLP 2026 Submission

## Overview

LLM agents executing long-horizon tasks frequently fail due to errors that cascade silently across interdependent tool calls. We find that **72% of recoverable failures require modifying multiple consecutive steps**, not just a single action. This repository implements the **Minimal Repair Subtrajectory (MRS)** framework: the shortest contiguous span of a failed trajectory whose verifier-backed replay-replacement restores task success.

<p align="center">
  <img src="assets/figure_1_paradigm_comparison.png" width="90%" alt="MRS vs step-level and trajectory-level repair"/>
</p>

### Key Results

- MRS outperforms full-trajectory imitation by up to **+53.3 pp** under restricted output budgets
- A single cross-domain MRS demonstration recovers **76.7%** of failures on the real-world tau2 telecom benchmark
- A three-model ensemble achieves **100% recovery** on a 30-task slice where baselines collapse
- LoRA fine-tuning with MRS yields **+15.4 pp** over full-trajectory objectives

## Repository Structure

```
minimal-repair-subtrajectory/
├── benchmarks/
│   ├── dependent_tools/          # Controlled benchmark: 7 failure templates, stateful tool chains
│   │   ├── env.py                # Environment with state-dependent tool execution
│   │   ├── oracle.py             # Exhaustive upper-bound span search (reference plan)
│   │   ├── runner.py             # Trajectory generation and failure injection
│   │   ├── ranking.py            # Anchor localization for controlled setting
│   │   └── doctor_model_v2.py    # Doctor LLM integration for controlled benchmark
│   ├── dependent_booking/        # Second failure family (time-bounded holds, payment chains)
│   │   └── env.py
│   └── tau2/                     # tau2-bench integration for real-world evaluation
│       ├── repair_execution.py   # Replay-based repair execution on tau2
│       ├── runner.py             # End-to-end tau2 evaluation driver
│       └── normalize.py          # Trajectory normalization utilities
├── runtime/
│   ├── search/
│   │   ├── minimal_repair_search.py   # Core MRS extraction loop (Algorithm 1)
│   │   ├── start_point_ranker.py      # Anchor proposal via heuristic signals
│   │   ├── repair_generator.py        # Doctor LLM: replacement subtrajectory generation
│   │   ├── span.py                    # ContiguousSpan data structure
│   │   ├── branch_executor.py         # Replay-replacement execution engine
│   │   └── search_config.py           # Search hyperparameters (K, H, B)
│   ├── analysis/
│   │   ├── plot_hstar.py              # Figure 2: h* distribution plots
│   │   └── recoverability_report.py   # Recoverability metrics computation
│   └── io/
│       ├── trajectory_schema.py       # Unified trajectory representation
│       └── save_utils.py
├── scripts/
│   ├── run_controlled_benchmark.py           # Reproduce Section 3 trajectory analysis
│   ├── run_tau2_repair.py                    # Reproduce Section 5 tau2 experiments
│   ├── run_in_context_evaluation.py          # Reproduce Section 5.2 in-context results
│   ├── run_sft_training.py                   # Reproduce Section 5.3 LoRA fine-tuning
│   ├── run_anchor_keyword_ablation.py        # Reproduce Appendix D ablation
│   └── render_figures.py                     # Generate all paper figures
├── configs/
│   └── default_search.yaml        # Default search configuration
├── data/
│   └── v8_all_runs_20260514.json  # Complete evaluation ledger (100+ runs)
├── requirements.txt
└── README.md
```

## Code Release

> **The full codebase, evaluation data, and reproduction scripts are being prepared for public release.** We are cleaning and documenting the code to ensure full reproducibility. The release will include:
>
> - Complete controlled benchmark generator (`DependentTools` and `DependentBooking`)
> - Automated MRS extraction pipeline for tau2-bench
> - In-context evaluation and LoRA fine-tuning scripts
> - Pre-computed evaluation ledger (`v8_all_runs_20260514.json`) covering all 100+ runs
> - All figure rendering scripts
>
> **Expected release: upon paper acceptance.**
>
> In the meantime, please refer to the repository structure below and the paper appendix for implementation details.

## Citation

```bibtex
@inproceedings{anonymous2026mrs,
  title     = {Minimal Repair Subtrajectories: A Verifier-Certified Recovery Unit for Long-Horizon Agent Tasks},
  author    = {Anonymous},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2026},
  note      = {Under review}
}
```

## License

This project is released under the [MIT License](LICENSE).
