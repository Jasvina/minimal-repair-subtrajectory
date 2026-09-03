from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from VRSO.formal_experiments.benchmarks.dependent_tools.runner import (  # noqa: E402
    load_dataset,
)
from VRSO.formal_experiments.benchmarks.dependent_tools.ranking import (  # noqa: E402
    rank_dependent_tool_starts,
)
from VRSO.formal_experiments.benchmarks.dependent_tools.span_proposer import (  # noqa: E402
    DSAStepRelevanceSpanProposer,
    _verify_predicted_span,
)
from VRSO.formal_experiments.runtime.io.save_utils import load_json, save_json  # noqa: E402
from VRSO.formal_experiments.runtime.search.span import ContiguousSpan  # noqa: E402


def _mean_std(values: list[float]) -> dict[str, float]:
    if not values:
        return {'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0}
    return {
        'mean': statistics.fmean(values),
        'std': statistics.stdev(values) if len(values) > 1 else 0.0,
        'min': min(values),
        'max': max(values),
    }


def _fmt(metric: dict[str, float]) -> str:
    return f"{metric['mean']:.4f} +- {metric['std']:.4f}"


def _oracle_span(row: dict[str, Any]) -> ContiguousSpan:
    oracle = row.get('oracle_repair_span') or {}
    return ContiguousSpan.from_dict(oracle['minimal_failure_span'])


def _oracle_length(row: dict[str, Any]) -> int:
    oracle = row.get('oracle_repair_span') or {}
    return int(oracle['minimal_span_length'])


def _candidate_anchors(row: dict[str, Any], *, top_k: int) -> list[int]:
    ranked = rank_dependent_tool_starts(row, top_k=top_k)
    return [int(candidate['step_id']) for candidate in ranked]


def _evaluate_seed(
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    seed: int,
    dsa_top_k: int,
    anchor_top_k: int,
) -> dict[str, Any]:
    proposer = DSAStepRelevanceSpanProposer(top_k=dsa_top_k)
    proposer.fit(train_rows)

    examples = 0
    recovered = 0
    exact_minimal_without_shrink = 0
    contained_oracle = 0
    shrink_reduces_length = 0
    shrink_changes_certificate = 0
    unshrunk_lengths: list[float] = []
    shrunk_lengths: list[float] = []
    length_reductions: list[float] = []
    anchor_attempts: list[float] = []

    details: list[dict[str, Any]] = []
    for row in eval_rows:
        oracle = row.get('oracle_repair_span') or {}
        if not oracle.get('recovered') or not oracle.get('minimal_failure_span'):
            continue
        examples += 1
        oracle_span = _oracle_span(row)
        oracle_len = _oracle_length(row)

        chosen_span: ContiguousSpan | None = None
        chosen_anchor: int | None = None
        attempted_anchors = _candidate_anchors(row, top_k=anchor_top_k)
        for anchor in attempted_anchors:
            proposed = proposer.predict_span(row, anchor)
            if _verify_predicted_span(row, proposed):
                chosen_span = proposed
                chosen_anchor = anchor
                break

        if chosen_span is None:
            details.append(
                {
                    'example_id': row.get('example_id'),
                    'failure_template': row.get('failure_template'),
                    'recovered': False,
                    'oracle_span': oracle_span.to_dict(),
                    'oracle_length': oracle_len,
                    'anchor_attempts': len(attempted_anchors),
                }
            )
            continue

        recovered += 1
        anchor_attempts.append(float((attempted_anchors.index(chosen_anchor) + 1) if chosen_anchor in attempted_anchors else len(attempted_anchors)))

        exact = (
            chosen_span.start_step == oracle_span.start_step
            and chosen_span.end_step == oracle_span.end_step
        )
        contains = (
            chosen_span.start_step <= oracle_span.start_step
            and chosen_span.end_step >= oracle_span.end_step
        )
        exact_minimal_without_shrink += int(exact)
        contained_oracle += int(contains)

        unshrunk_len = float(chosen_span.span_length)
        shrunk_len = float(oracle_len)
        unshrunk_lengths.append(unshrunk_len)
        shrunk_lengths.append(shrunk_len)
        length_reductions.append(max(unshrunk_len - shrunk_len, 0.0))
        shrink_reduces_length += int(unshrunk_len > shrunk_len)
        shrink_changes_certificate += int(not exact)

        details.append(
            {
                'example_id': row.get('example_id'),
                'failure_template': row.get('failure_template'),
                'recovered': True,
                'chosen_anchor': chosen_anchor,
                'proposed_span': chosen_span.to_dict(),
                'oracle_span': oracle_span.to_dict(),
                'oracle_length': oracle_len,
                'exact_minimal_without_shrink': exact,
                'oracle_contained_in_proposal': contains,
                'span_length_reduction_after_oracle_shrink': max(unshrunk_len - shrunk_len, 0.0),
                'anchor_attempts': len(attempted_anchors),
            }
        )

    denom = max(examples, 1)
    rec_denom = max(recovered, 1)
    return {
        'seed': seed,
        'dsa_top_k': dsa_top_k,
        'anchor_top_k': anchor_top_k,
        'examples': examples,
        'recovered': recovered,
        'unshrunk_recoverability': recovered / denom,
        'minimal_certificate_without_shrink': exact_minimal_without_shrink / denom,
        'minimal_certificate_after_oracle_shrink': recovered / denom,
        'oracle_contained_in_successful_proposal': contained_oracle / rec_denom,
        'successful_proposals_requiring_shrink': shrink_changes_certificate / rec_denom,
        'successful_proposals_with_length_reduction': shrink_reduces_length / rec_denom,
        'avg_unshrunk_span_length': statistics.fmean(unshrunk_lengths) if unshrunk_lengths else 0.0,
        'avg_shrunk_minimal_span_length': statistics.fmean(shrunk_lengths) if shrunk_lengths else 0.0,
        'avg_span_length_reduction': statistics.fmean(length_reductions) if length_reductions else 0.0,
        'avg_anchor_attempts_until_success': statistics.fmean(anchor_attempts) if anchor_attempts else 0.0,
        'details': details,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scalar_keys = [
        'unshrunk_recoverability',
        'minimal_certificate_without_shrink',
        'minimal_certificate_after_oracle_shrink',
        'oracle_contained_in_successful_proposal',
        'successful_proposals_requiring_shrink',
        'successful_proposals_with_length_reduction',
        'avg_unshrunk_span_length',
        'avg_shrunk_minimal_span_length',
        'avg_span_length_reduction',
        'avg_anchor_attempts_until_success',
    ]
    return {
        key: _mean_std([float(row[key]) for row in rows])
        for key in scalar_keys
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# Dependent-Tools Shrink Quality Ablation',
        '',
        'This ablation measures whether successful wide local repairs already form minimal certificates.',
        'For each successful proposed span, the controlled oracle gives the post-hoc minimal certificate length.',
        '',
        f"- source run: `{payload['source_run']}`",
        f"- anchor top-k: `{payload['anchor_top_k']}`",
        f"- seeds: `{', '.join(str(seed) for seed in payload['seeds'])}`",
        '',
        '| DSA top-k | unshrunk recovery | minimal cert. before shrink | minimal cert. after shrink | require shrink among successes | length-reduction among successes | avg span before | avg span after |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['aggregate_by_dsa_top_k']:
        agg = row['aggregate']
        lines.append(
            f"| `{row['dsa_top_k']}` | "
            f"`{_fmt(agg['unshrunk_recoverability'])}` | "
            f"`{_fmt(agg['minimal_certificate_without_shrink'])}` | "
            f"`{_fmt(agg['minimal_certificate_after_oracle_shrink'])}` | "
            f"`{_fmt(agg['successful_proposals_requiring_shrink'])}` | "
            f"`{_fmt(agg['successful_proposals_with_length_reduction'])}` | "
            f"`{_fmt(agg['avg_unshrunk_span_length'])}` | "
            f"`{_fmt(agg['avg_shrunk_minimal_span_length'])}` |"
        )
    lines.extend(
        [
            '',
            'Interpretation: high unshrunk recovery with low minimal-cert-before-shrink means the repair can succeed while still over-replacing. The shrink step converts these successes into minimal, auditable certificates.',
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description='Quantify how much post-hoc shrinking improves certificate quality.')
    parser.add_argument('--source-run', default='emnlp2026_extended_512_1024_local')
    parser.add_argument('--dsa-top-k-values', default='2,3,4,5')
    parser.add_argument('--anchor-top-k', type=int, default=2)
    parser.add_argument('--output-name')
    parser.add_argument(
        '--output-root',
        default=str(
            Path(__file__).resolve().parents[1]
            / 'workspace'
            / 'outputs'
            / 'dependent_tools'
            / 'runs'
        ),
    )
    args = parser.parse_args()

    source_root = Path(args.output_root) / args.source_run
    aggregate_summary = load_json(source_root / 'aggregate_summary.json')
    dsa_top_k_values = [int(item.strip()) for item in args.dsa_top_k_values.split(',') if item.strip()]
    output_name = args.output_name or f'shrink_quality_{args.source_run}'
    output_dir = Path(args.output_root) / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    aggregate_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    for dsa_top_k in dsa_top_k_values:
        seed_rows: list[dict[str, Any]] = []
        for seed_payload in aggregate_summary['per_seed']:
            seed = int(seed_payload['seed'])
            train_rows, eval_rows = load_dataset(
                seed_payload['dataset_paths']['train_jsonl'],
                seed_payload['dataset_paths']['eval_jsonl'],
            )
            seed_result = _evaluate_seed(
                train_rows=train_rows,
                eval_rows=eval_rows,
                seed=seed,
                dsa_top_k=dsa_top_k,
                anchor_top_k=args.anchor_top_k,
            )
            seed_rows.append({k: v for k, v in seed_result.items() if k != 'details'})
            detail_rows.append(seed_result)

        aggregate_rows.append(
            {
                'dsa_top_k': dsa_top_k,
                'per_seed': seed_rows,
                'aggregate': _aggregate(seed_rows),
            }
        )

    payload = {
        'source_run': args.source_run,
        'anchor_top_k': args.anchor_top_k,
        'dsa_top_k_values': dsa_top_k_values,
        'seeds': [int(row['seed']) for row in aggregate_summary['per_seed']],
        'aggregate_by_dsa_top_k': aggregate_rows,
        'details_by_seed': detail_rows,
        'caveat': (
            'The after-shrink certificate uses the controlled oracle minimal span. '
            'This measures certificate-quality headroom, not a deployment-time oracle.'
        ),
    }
    json_path = output_dir / 'shrink_quality_ablation.json'
    md_path = output_dir / 'shrink_quality_ablation.md'
    save_json(json_path, payload)
    md_path.write_text(_render_markdown(payload))
    print({'json': str(json_path), 'markdown': str(md_path)})


if __name__ == '__main__':
    main()
