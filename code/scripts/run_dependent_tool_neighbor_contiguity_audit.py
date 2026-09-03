from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import statistics
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from VRSO.formal_experiments.benchmarks.dependent_tools.env import (  # noqa: E402
    DependentToolTask,
    execute_plan_templates,
    task_success,
)
from VRSO.formal_experiments.benchmarks.dependent_tools.oracle import plan_from_dicts  # noqa: E402
from VRSO.formal_experiments.benchmarks.dependent_tools.runner import generate_dataset  # noqa: E402
from VRSO.formal_experiments.runtime.io.save_utils import save_json  # noqa: E402


def succeeds(row: dict[str, Any], repaired: list[Any]) -> bool:
    task = DependentToolTask(**row['task'])
    _, state = execute_plan_templates(task, repaired)
    return task_success(state, task)


def replace_indices(row: dict[str, Any], indices: set[int]) -> list[Any]:
    failed = plan_from_dicts(row['failed_plan'])
    correct = plan_from_dicts(row['correct_plan'])
    return [correct[i] if i in indices else step for i, step in enumerate(failed)]


def minimal_action_set(row: dict[str, Any]) -> tuple[list[int] | None, int]:
    failed = row['failed_plan']
    correct = row['correct_plan']
    differing = [i for i, (a, b) in enumerate(zip(failed, correct)) if a != b]
    calls = 0
    for size in range(len(differing) + 1):
        for subset in combinations(differing, size):
            calls += 1
            if succeeds(row, replace_indices(row, set(subset))):
                return list(subset), calls
    return None, calls


def centered_window(length: int, center: int, width: int) -> list[int]:
    width = min(width, length)
    start = max(0, center - width // 2)
    start = min(start, length - width)
    return list(range(start, start + width))


def evaluate(seed_values: list[int], eval_count: int) -> dict[str, Any]:
    details: list[dict[str, Any]] = []
    for seed in seed_values:
        rows = generate_dataset(
            train_count=0,
            eval_count=eval_count,
            seed=seed,
            max_span_length=4,
            failure_set='extended',
        )['eval']
        for row_index, row in enumerate(rows):
            oracle = row['oracle_repair_span']
            span = oracle['minimal_failure_span']
            start = int(span['start_step'])
            h_star = int(span['span_length'])
            length = len(row['failed_plan'])
            core = list(range(start, start + h_star))
            subset, subset_calls = minimal_action_set(row)
            assert subset is not None
            unrestricted_contiguous = not subset or subset == list(range(min(subset), max(subset) + 1))

            conditions = {
                'single_step_oracle_anchor': [start],
                'mrs': core,
                'fixed_window_3': centered_window(length, start, 3),
                'fixed_window_5': centered_window(length, start, 5),
                'oracle_nonminimal_hplus2': list(range(start, min(start + h_star + 2, length))),
                'corrected_suffix': list(range(start, length)),
                'full_trajectory': list(range(length)),
                'trajectory_diff': [i for i, (a, b) in enumerate(zip(row['failed_plan'], row['correct_plan'])) if a != b],
                'unrestricted_minimum': subset,
            }
            outcomes = {
                name: {
                    'success': succeeds(row, replace_indices(row, set(indices))),
                    'actions': len(indices),
                    'indices': indices,
                }
                for name, indices in conditions.items()
            }
            details.append(
                {
                    'seed': seed,
                    'row_index': row_index,
                    'example_id': row['example_id'],
                    'failure_template': row['failure_template'],
                    'h_star': h_star,
                    'unrestricted_size': len(subset),
                    'unrestricted_indices': subset,
                    'unrestricted_is_noncontiguous': not unrestricted_contiguous,
                    'contiguity_overhead': h_star - len(subset),
                    'subset_verifier_calls': subset_calls,
                    'conditions': outcomes,
                }
            )

    condition_names = list(details[0]['conditions'])
    aggregate = {}
    for name in condition_names:
        successful = [row['conditions'][name] for row in details if row['conditions'][name]['success']]
        aggregate[name] = {
            'recovered': len(successful),
            'total': len(details),
            'recovery_rate': len(successful) / len(details),
            'mean_actions_all': statistics.fmean(row['conditions'][name]['actions'] for row in details),
            'mean_actions_success': statistics.fmean(row['actions'] for row in successful) if successful else None,
        }
    noncontiguous = sum(row['unrestricted_is_noncontiguous'] for row in details)
    return {
        'protocol': {
            'seeds': seed_values,
            'eval_count_per_seed': eval_count,
            'total': len(details),
            'failure_set': 'extended',
            'note': 'Gold correct actions are used only for an oracle structural audit, not as model input.',
        },
        'aggregate': aggregate,
        'contiguity': {
            'noncontiguous_count': noncontiguous,
            'total': len(details),
            'noncontiguous_fraction': noncontiguous / len(details),
            'mean_contiguity_overhead': statistics.fmean(row['contiguity_overhead'] for row in details),
            'max_contiguity_overhead': max(row['contiguity_overhead'] for row in details),
            'mean_subset_verifier_calls': statistics.fmean(row['subset_verifier_calls'] for row in details),
        },
        'details': details,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# Neighboring Repair Units and Contiguity Audit',
        '',
        f"Total instances: {payload['protocol']['total']} across {len(payload['protocol']['seeds'])} seeds.",
        '',
        '| Condition | Recovery | Mean replaced actions |',
        '| --- | ---: | ---: |',
    ]
    for name, row in payload['aggregate'].items():
        lines.append(f"| `{name}` | {row['recovered']}/{row['total']} ({100 * row['recovery_rate']:.1f}%) | {row['mean_actions_all']:.2f} |")
    c = payload['contiguity']
    lines.extend(
        [
            '',
            '## Contiguity',
            '',
            f"- non-contiguous unrestricted minima: {c['noncontiguous_count']}/{c['total']} ({100*c['noncontiguous_fraction']:.1f}%)",
            f"- mean contiguous-span overhead: {c['mean_contiguity_overhead']:.2f} actions",
            f"- maximum contiguous-span overhead: {c['max_contiguity_overhead']} actions",
            '',
            'This oracle audit measures structural sufficiency and action cost. It does not measure downstream ICL quality.',
        ]
    )
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', default='3,7,11,13,17,19,23,29,31,37,41,43,47,53,59')
    parser.add_argument('--eval-count', type=int, default=64)
    parser.add_argument('--output-dir', default=str(REPO_ROOT / 'VRSO/formal_experiments/workspace/outputs/dependent_tools/runs/aaai2027_neighbor_contiguity'))
    args = parser.parse_args()
    payload = evaluate([int(x) for x in args.seeds.split(',') if x], args.eval_count)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / 'audit.json', payload)
    (output / 'audit.md').write_text(render_markdown(payload), encoding='utf-8')
    print(json.dumps({'json': str(output / 'audit.json'), 'markdown': str(output / 'audit.md'), 'aggregate': payload['aggregate'], 'contiguity': payload['contiguity']}, indent=2))


if __name__ == '__main__':
    main()
