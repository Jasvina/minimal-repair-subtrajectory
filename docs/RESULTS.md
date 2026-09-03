# Results and Claim Map

## Controlled evidence

| Evidence | Reported result | Artifact |
|---|---:|---|
| Full DependentTools analysis | 81,920 failures; 72% require 2–4 repaired steps | `code/VRSO/formal_experiments/benchmarks/dependent_tools/` |
| Fresh structural audit | 960 failures over 15 seeds | `code/results/controlled_15seed_summary.json` |
| Neighboring repair units | Same recovery as wider units with fewer replaced actions | `code/results/neighbor_contiguity_summary.md` |
| DependentBooking | 908 failures; 638 recovered; 120 multi-step recoveries | `code/results/dependent_booking_summary.json` |

## Replayable and public environments

| Environment | Evaluation role | Artifact |
|---|---|---|
| tau2 | Strict replay on naturally occurring failures | `code/VRSO/formal_experiments/benchmarks/tau2/` |
| ToolSandbox | Milestone/minefield-certified recovery | `code/results/toolsandbox_summary.md` |
| AppWorld | Executable application-state verification | `code/results/appworld_summary.json` |
| ALFWorld | Binary verification and prefix-validity analysis | `code/results/summary_alfworld_*_valid_seen.json` |

Controlled exhaustive replay establishes exact minimality within the fixed
candidate space. Public experiments establish verifier-certified recovery and
characterize when retaining a trajectory prefix is useful.

## Supervision experiments

The preparation, LoRA training, and evaluation entry points are under
`code/scripts/`. With matched examples, the paper reports 67.3% recovery for
MRS supervision versus 51.9% for full-trajectory supervision.

