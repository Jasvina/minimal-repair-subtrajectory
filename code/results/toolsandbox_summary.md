# ToolSandbox matched recovery summary

The eligible cohort contains 91 of 129 canonical `NO_DISTRACTION_TOOLS` scenarios; 38 scenarios require an unavailable RapidAPI service. Functional success requires all non-linguistic milestones and no minefields.

DeepSeek-V3 succeeds on 60/91 tasks, leaving 31 failures. Qwen3-Max succeeds on 66/91 tasks, leaving 25 failures. Every repair policy is evaluated on every failure of the corresponding model.

| Model | Failures | Retry | Fixed-1 | Fixed-3 | Fixed-5 | Doctor B=1 | Doctor B=3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V3 | 31 | 6 | 6 | 9 | 9 | 9 | 11 |
| Qwen3-Max | 25 | 7 | 6 | 9 | 9 | 11 | 11 |

For DeepSeek-V3, doctor B=3 versus retry has seven doctor-only and two retry-only successes (exact McNemar p=0.180). For Qwen3-Max, the counts are four and zero (p=0.125).

Checkpoint candidates regenerate the suffix. These cells measure verifier-certified local recovery, not exhaustive MRS minimality.
