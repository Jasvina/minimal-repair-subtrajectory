# Neighboring Repair Units and Contiguity Audit

Total: 960 instances over 15 seeds.

| Method | Recovery | Mean actions |
| --- | ---: | ---: |
| `single_step_oracle_anchor` | 143/960 (14.9%) | 1.00 |
| `mrs` | 960/960 (100.0%) | 2.53 |
| `fixed_window_3` | 444/960 (46.2%) | 3.00 |
| `fixed_window_5` | 960/960 (100.0%) | 5.00 |
| `oracle_nonminimal_hplus2` | 960/960 (100.0%) | 4.26 |
| `corrected_suffix` | 960/960 (100.0%) | 5.61 |
| `full_trajectory` | 960/960 (100.0%) | 8.00 |
| `trajectory_diff` | 960/960 (100.0%) | 2.53 |
| `unrestricted_minimum` | 960/960 (100.0%) | 2.26 |

## Contiguity

- non-contiguous minima: 261/960 (27.2%)
- mean overhead of contiguous MRS: 0.27 actions
- maximum overhead: 1 action(s)

Gold correct actions are used only for this oracle structural audit.
