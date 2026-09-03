from __future__ import annotations

import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1] / 'workspace/outputs/dependent_tools/runs'
SEEDS = [3, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59]


def main() -> None:
    payloads = [json.loads((ROOT / f'aaai2027_neighbor_contiguity_seed_{seed}/audit.json').read_text()) for seed in SEEDS]
    details = [row for payload in payloads for row in payload['details']]
    names = list(details[0]['conditions'])
    aggregate = {}
    for name in names:
        outcomes = [row['conditions'][name] for row in details]
        successes = [outcome for outcome in outcomes if outcome['success']]
        aggregate[name] = {
            'recovered': len(successes),
            'total': len(outcomes),
            'recovery_rate': len(successes) / len(outcomes),
            'mean_actions': statistics.fmean(outcome['actions'] for outcome in outcomes),
        }
    noncontiguous = sum(row['unrestricted_is_noncontiguous'] for row in details)
    contiguity = {
        'noncontiguous_count': noncontiguous,
        'total': len(details),
        'noncontiguous_fraction': noncontiguous / len(details),
        'mean_contiguity_overhead': statistics.fmean(row['contiguity_overhead'] for row in details),
        'max_contiguity_overhead': max(row['contiguity_overhead'] for row in details),
    }
    result = {'seeds': SEEDS, 'total': len(details), 'aggregate': aggregate, 'contiguity': contiguity, 'details': details}
    output = ROOT / 'aaai2027_neighbor_contiguity'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# Neighboring Repair Units and Contiguity Audit', '', f'Total: {len(details)} instances over 15 seeds.', '', '| Method | Recovery | Mean actions |', '| --- | ---: | ---: |']
    for name, row in aggregate.items():
        lines.append(f"| `{name}` | {row['recovered']}/{row['total']} ({100*row['recovery_rate']:.1f}%) | {row['mean_actions']:.2f} |")
    lines += ['', '## Contiguity', '', f"- non-contiguous minima: {noncontiguous}/{len(details)} ({100*contiguity['noncontiguous_fraction']:.1f}%)", f"- mean overhead of contiguous MRS: {contiguity['mean_contiguity_overhead']:.2f} actions", f"- maximum overhead: {contiguity['max_contiguity_overhead']} action(s)", '', 'Gold correct actions are used only for this oracle structural audit.']
    (output / 'audit.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'aggregate': aggregate, 'contiguity': contiguity}, indent=2))


if __name__ == '__main__':
    main()
