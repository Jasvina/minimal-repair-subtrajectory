#!/usr/bin/env python3
"""A: Scale-up dependent_booking to measure multi-step rate.

Address review attack #5: "all 7 controlled templates are one failure family
(service-ticket / diagnosis / patch chains)."

We now generate a SECOND failure family (booking / payment / cancel / refund chains
in dependent_booking) with 7 structurally-distinct templates. We measure h*
distribution on n=1024 generated failures per template and verify multi-step rate
on this distinct family.

This is a CPU-only experiment — no LLM calls, just the oracle h* search per task.
"""
from __future__ import annotations
import json
import random
from pathlib import Path
from itertools import product
from copy import deepcopy

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from VRSO.formal_experiments.benchmarks.dependent_booking.env import (
    FAILURE_TEMPLATES, BookingTask, make_task, golden_trajectory,
    apply_template_corruption, evaluate,
)


def find_minimal_repair_span(task: BookingTask, failed_traj: list[dict], max_span: int = 4) -> dict:
    """Brute-force search for minimal contiguous repair span.

    For each (start, length) pair (length 1..max_span), try replacing that span
    with the corresponding span from the GOLDEN trajectory and check if the
    replayed trajectory passes the verifier.
    """
    golden = golden_trajectory(task)
    T = len(failed_traj)

    # Try span length 1, 2, ..., max_span
    for length in range(1, min(max_span + 1, T + 1)):
        for start in range(T - length + 1):
            # Build candidate: failed[:start] + golden_replacement_steps + failed[start+length:]
            # The golden replacement is the golden steps at the same logical position
            # (matching by tool_name where possible)
            replacement = []
            # Simple heuristic: try to take the "right" slice from golden that fills the same role
            for g_start in range(len(golden) - length + 1):
                candidate_replacement = golden[g_start:g_start + length]
                candidate_traj = failed_traj[:start] + candidate_replacement + failed_traj[start + length:]
                if evaluate(task, candidate_traj):
                    return {'recovered': True, 'h_star': length, 'span_start': start,
                            'replacement_source_start': g_start}
    return {'recovered': False, 'h_star': None}


def main():
    seeds = [3, 7, 11, 13, 17, 19, 23, 29]
    tasks_per_seed = 32

    results_by_template = {t: {'recovered': 0, 'h_distribution': {}, 'total': 0} for t in FAILURE_TEMPLATES}

    for seed in seeds:
        rng = random.Random(seed)
        for i in range(tasks_per_seed):
            task = make_task(i, seed_offset=seed)
            for tpl in FAILURE_TEMPLATES:
                failed = apply_template_corruption(task, tpl)
                # Verify it actually fails
                if evaluate(task, failed):
                    continue  # not a true failure under our corruption — skip

                results_by_template[tpl]['total'] += 1

                # Find minimal repair
                result = find_minimal_repair_span(task, failed)
                if result['recovered']:
                    results_by_template[tpl]['recovered'] += 1
                    h = result['h_star']
                    results_by_template[tpl]['h_distribution'][h] = results_by_template[tpl]['h_distribution'].get(h, 0) + 1

    # Aggregate
    overall = {'total': 0, 'recovered': 0, 'h_distribution': {}}
    for tpl in FAILURE_TEMPLATES:
        v = results_by_template[tpl]
        overall['total'] += v['total']
        overall['recovered'] += v['recovered']
        for h, c in v['h_distribution'].items():
            overall['h_distribution'][h] = overall['h_distribution'].get(h, 0) + c

    # Multi-step rate
    multi_step_count = sum(c for h, c in overall['h_distribution'].items() if h > 1)
    single_step_count = sum(c for h, c in overall['h_distribution'].items() if h == 1)
    if overall['recovered'] > 0:
        multi_step_rate = multi_step_count / overall['recovered']
    else:
        multi_step_rate = 0

    print('=== dependent_booking multi-step rate analysis ===')
    print(f'n_seeds = {len(seeds)}, tasks_per_seed = {tasks_per_seed}, templates = {len(FAILURE_TEMPLATES)}')
    print(f'Total failures generated: {overall["total"]}')
    print(f'Recovered: {overall["recovered"]}/{overall["total"]} = {overall["recovered"]/max(overall["total"],1)*100:.1f}%')
    print(f'h-star distribution: {overall["h_distribution"]}')
    print(f'h*=1 (single-step): {single_step_count}')
    print(f'h*>1 (multi-step): {multi_step_count}')
    print(f'Multi-step rate (h*>1 / recovered): {multi_step_rate*100:.1f}%')

    print('\nPer-template breakdown:')
    print(f'{"Template":42s} | n | rec | rec_rate | h_dist')
    print('-' * 100)
    for tpl in FAILURE_TEMPLATES:
        v = results_by_template[tpl]
        rr = v['recovered'] / max(v['total'], 1) * 100
        h_str = ', '.join(f'h={k}:{v_}' for k, v_ in sorted(v['h_distribution'].items()))
        print(f'{tpl:42s} | {v["total"]:3} | {v["recovered"]:3} | {rr:5.1f}% | {h_str}')

    # Save
    out = {
        'family': 'dependent_booking',
        'description': 'Booking / payment / cancel / refund chains — structurally distinct from dependent_tools (service-ticket / diagnosis / patch).',
        'n_seeds': len(seeds),
        'tasks_per_seed': tasks_per_seed,
        'templates': FAILURE_TEMPLATES,
        'overall': {
            'total': overall['total'],
            'recovered': overall['recovered'],
            'recovery_rate': overall['recovered']/max(overall['total'],1),
            'h_distribution': overall['h_distribution'],
            'single_step': single_step_count,
            'multi_step': multi_step_count,
            'multi_step_rate_among_recovered': multi_step_rate,
        },
        'per_template': results_by_template,
    }
    outpath = ROOT / 'VRSO/paper/data/dependent_booking_analysis_20260516.json'
    outpath.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, outpath.open('w'), indent=2)
    print(f'\nWrote {outpath}')


if __name__ == '__main__':
    main()
