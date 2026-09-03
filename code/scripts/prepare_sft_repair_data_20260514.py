#!/usr/bin/env python3
"""W1: Prepare SFT data for MRS-cert vs full-trajectory comparison.

This is the highest-impact missing experiment for VRSO EMNLP submission.
The advisor's original plan was to train a doctor model with DPO on
(failed_prefix, certified_local_span, replacement_program) tuples. This
script generates the data prerequisite: two parallel datasets that differ
ONLY in the completion form.

Output: two JSONL files with identical prompts and seed/row indices, where
the completion is either an MRS certificate (compact verifier-valid local
repair) or a full corrected trajectory.

Each line:
    {
      "prompt": str,
      "completion": str,
      "metadata": {
        "seed": int,
        "row_index": int,
        "example_id": str,
        "failure_template": str,
        "oracle_minimal_span_length": int,
        "demo_style": "mrs_cert" | "full_trajectory"
      }
    }

Usage:
    python3 prepare_sft_repair_data_20260514.py \\
        --failure-set extended \\
        --seeds 3,7,11,13,17,19,23,29,31,37,41,43,47,53,59 \\
        --train-count 512 \\
        --eval-count 0 \\
        --max-span-length 4 \\
        --output-dir VRSO/formal_experiments/workspace/data/sft_repair_20260514

This produces ~7680 training rows per dataset (15 seeds * 512). Eval rows are
intentionally 0 here; use a separate run with eval-count > 0 for held-out eval.

Companion held-out eval:
    python3 prepare_sft_repair_data_20260514.py \\
        --failure-set extended \\
        --seeds 61,67,71,73  \\
        --train-count 0 \\
        --eval-count 256 \\
        --max-span-length 4 \\
        --output-dir VRSO/formal_experiments/workspace/data/sft_repair_eval_heldout_20260514
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from VRSO.formal_experiments.benchmarks.dependent_tools.runner import generate_dataset  # noqa: E402


SYSTEM_PROMPT = 'You are a careful long-horizon trajectory repair model. Return JSON only.'

USER_PROMPT_TEMPLATE = """Repair this dependent-tool trajectory by emitting a single contiguous local repair.

Rules:
- Return strict JSON only.
- Use one contiguous local span.
- Prefer the shortest local repair that restores final task success.
- Use placeholder args such as "$task.target_service", "$task.issue_type",
  "$task.expected_patch", and "$state.open_ticket_id" when appropriate.

Target task:
{task_json}

Target failed plan, indexed from 0:
{failed_plan_json}

Target failed final critical state:
{final_state_json}

Return exactly this JSON schema:
{{
  "start_step": 0,
  "delete_length": 1,
  "replacement_steps": [
    {{
      "tool_name": "select_service",
      "args": {{"service_name": "$task.target_service"}},
      "label": "optional_short_label"
    }}
  ],
  "rationale": "brief reason"
}}
""".strip()


def _safe_json(obj: Any, *, indent: int = 0) -> str:
    if indent:
        return json.dumps(obj, ensure_ascii=False, indent=indent)
    return json.dumps(obj, ensure_ascii=False)


def _critical_state(final_state: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(final_state, dict):
        return {}
    keep = ('selected_service', 'open_ticket_id', 'diagnostic_outcome',
            'staged_patch', 'verified_service', 'closed_ticket_id')
    return {k: final_state.get(k) for k in keep if k in final_state}


def _build_prompt(row: dict[str, Any]) -> str:
    final_state = (row.get('failed_trajectory') or {}).get('final_state') or {}
    return USER_PROMPT_TEMPLATE.format(
        task_json=_safe_json(row['task']),
        failed_plan_json=_safe_json(row['failed_plan']),
        final_state_json=_safe_json(_critical_state(final_state)),
    )


def _mrs_completion(row: dict[str, Any]) -> str:
    oracle = row.get('oracle_repair_span') or {}
    span = oracle.get('minimal_failure_span') or {}
    completion = {
        'start_step': int(span['start_step']),
        'delete_length': int(span['span_length']),
        'replacement_steps': oracle.get('repair_plan') or [],
        'rationale': f"Replace span [{span['start_step']}..{int(span['start_step']) + int(span['span_length']) - 1}] with the minimal repair plan.",
    }
    return _safe_json(completion)


def _full_traj_completion(row: dict[str, Any]) -> str:
    failed_plan = row.get('failed_plan') or []
    correct_plan = row.get('correct_plan') or []
    completion = {
        'start_step': 0,
        'delete_length': len(failed_plan),
        'replacement_steps': correct_plan,
        'rationale': 'Replace the whole failed plan with the full corrected trajectory.',
    }
    return _safe_json(completion)


def _row_to_sft_record(
    row: dict[str, Any],
    *,
    demo_style: str,
    seed: int,
    row_index: int,
) -> dict[str, Any]:
    prompt = _build_prompt(row)
    if demo_style == 'mrs_cert':
        completion = _mrs_completion(row)
    elif demo_style == 'full_trajectory':
        completion = _full_traj_completion(row)
    else:
        raise ValueError(demo_style)
    oracle = row.get('oracle_repair_span') or {}
    return {
        'prompt': prompt,
        'completion': completion,
        'system': SYSTEM_PROMPT,
        'metadata': {
            'seed': int(seed),
            'row_index': int(row_index),
            'example_id': row.get('example_id'),
            'failure_template': row.get('failure_template'),
            'oracle_minimal_span_length': oracle.get('minimal_span_length'),
            'demo_style': demo_style,
        },
    }


def _parse_seeds(raw: str) -> list[int]:
    return [int(t.strip()) for t in raw.split(',') if t.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description='Prepare SFT data: MRS vs full-trajectory.')
    parser.add_argument('--failure-set', default='extended',
                        choices=['core', 'expanded', 'extended', 'h4_only'])
    parser.add_argument('--seeds', required=True, help='Comma-separated seeds.')
    parser.add_argument('--train-count', type=int, default=512,
                        help='Per-seed training row count (use 0 to skip train split).')
    parser.add_argument('--eval-count', type=int, default=0,
                        help='Per-seed eval row count (use 0 to skip eval split).')
    parser.add_argument('--max-span-length', type=int, default=4)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = []
    if args.train_count > 0:
        splits.append(('train', args.train_count))
    if args.eval_count > 0:
        splits.append(('eval', args.eval_count))
    if not splits:
        raise SystemExit('Provide at least one of --train-count > 0 or --eval-count > 0.')

    seeds = _parse_seeds(args.seeds)
    print(f'[prep] seeds={seeds}, splits={splits}, failure_set={args.failure_set}')

    for split_name, count in splits:
        mrs_path = output_dir / f'{split_name}_mrs_cert.jsonl'
        full_path = output_dir / f'{split_name}_full_trajectory.jsonl'
        mrs_lines: list[str] = []
        full_lines: list[str] = []
        total_rows = 0
        for seed in seeds:
            ds = generate_dataset(
                seed=seed,
                train_count=count if split_name == 'train' else 0,
                eval_count=count if split_name == 'eval' else 0,
                failure_set=args.failure_set,
                max_span_length=args.max_span_length,
            )
            rows = ds[split_name]
            for row in rows:
                idx = int(row.get('row_index', total_rows))
                mrs = _row_to_sft_record(row, demo_style='mrs_cert', seed=seed, row_index=idx)
                full = _row_to_sft_record(row, demo_style='full_trajectory', seed=seed, row_index=idx)
                mrs_lines.append(json.dumps(mrs, ensure_ascii=False))
                full_lines.append(json.dumps(full, ensure_ascii=False))
                total_rows += 1

        mrs_path.write_text('\n'.join(mrs_lines) + '\n', encoding='utf-8')
        full_path.write_text('\n'.join(full_lines) + '\n', encoding='utf-8')
        # Write summary
        avg_mrs_completion_chars = sum(len(line) for line in mrs_lines) / max(len(mrs_lines), 1)
        avg_full_completion_chars = sum(len(line) for line in full_lines) / max(len(full_lines), 1)
        print(f'[prep] split={split_name} rows_per_arm={len(mrs_lines)} '
              f'mrs_avg_line_chars={avg_mrs_completion_chars:.0f} '
              f'full_avg_line_chars={avg_full_completion_chars:.0f}')

    # Config snapshot
    config_path = output_dir / 'sft_data_config.json'
    config_path.write_text(
        json.dumps({
            'failure_set': args.failure_set,
            'seeds': seeds,
            'train_count_per_seed': args.train_count,
            'eval_count_per_seed': args.eval_count,
            'max_span_length': args.max_span_length,
            'note': 'Two SFT datasets with IDENTICAL prompts and example_ids; '
                    'only the completion differs (MRS minimal cert vs full corrected trajectory).',
        }, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )
    print(f'[prep] done. Output dir: {output_dir}')


if __name__ == '__main__':
    main()
