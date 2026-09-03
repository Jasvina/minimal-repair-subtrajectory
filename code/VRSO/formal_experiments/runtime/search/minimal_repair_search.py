from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from VRSO.formal_experiments.runtime.io.save_utils import load_jsonl, save_jsonl
from VRSO.formal_experiments.runtime.search.repair_generator import RepairGenerationBackend
from VRSO.formal_experiments.runtime.search.search_config import SearchConfig
from VRSO.formal_experiments.runtime.search.start_point_ranker import rank_candidate_starts
from VRSO.formal_experiments.runtime.search.span import ContiguousSpan


@dataclass
class Tau2RepairSearchArtifacts:
    trajectory_results: list[dict[str, Any]]
    attempt_results: list[dict[str, Any]]


def load_or_build_candidate_span_starts(
    *,
    candidate_path: Path | None,
    trajectories: list[dict[str, Any]],
    config: SearchConfig,
) -> list[dict[str, Any]]:
    if candidate_path and candidate_path.exists():
        return load_jsonl(candidate_path)

    rows = []
    for trajectory in trajectories:
        rows.append(
            {
                'trajectory_id': trajectory.get('trajectory_id'),
                'benchmark': trajectory.get('benchmark'),
                'domain': trajectory.get('domain'),
                'task_id': trajectory.get('task_id'),
                'candidate_span_starts': rank_candidate_starts(
                    trajectory,
                    top_k=config.candidate_span_starts_per_failure,
                ),
            }
        )
    if candidate_path:
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        save_jsonl(candidate_path, rows)
    return rows


def build_repair_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_domain: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            'failed_trajectories': 0,
            'recovered_failures': 0,
            'recoverability_at_1': 0,
            'recoverability_at_2': 0,
            'recoverability_at_3': 0,
            'sum_minimal_span_length': 0.0,
            'sum_search_calls': 0.0,
        }
    )
    for row in rows:
        domain = str(row.get('domain', 'unknown'))
        bucket = by_domain[domain]
        bucket['failed_trajectories'] += 1
        bucket['sum_search_calls'] += float(row.get('num_search_calls', 0))
        minimal_span_length = row.get('minimal_recoverable_span_length')
        if row.get('recovered'):
            bucket['recovered_failures'] += 1
            bucket['sum_minimal_span_length'] += float(minimal_span_length or 0)
            if minimal_span_length is not None and minimal_span_length <= 1:
                bucket['recoverability_at_1'] += 1
            if minimal_span_length is not None and minimal_span_length <= 2:
                bucket['recoverability_at_2'] += 1
            if minimal_span_length is not None and minimal_span_length <= 3:
                bucket['recoverability_at_3'] += 1

    rendered: dict[str, Any] = {}
    for domain, bucket in by_domain.items():
        denom = max(bucket['failed_trajectories'], 1)
        recovered = max(bucket['recovered_failures'], 1)
        rendered[domain] = {
            'failed_trajectories': bucket['failed_trajectories'],
            'recovered_failures': bucket['recovered_failures'],
            'recoverability_at_1': bucket['recoverability_at_1'] / denom,
            'recoverability_at_2': bucket['recoverability_at_2'] / denom,
            'recoverability_at_3': bucket['recoverability_at_3'] / denom,
            'mean_minimal_span_length': (
                bucket['sum_minimal_span_length'] / recovered if bucket['recovered_failures'] > 0 else None
            ),
            'avg_search_calls': bucket['sum_search_calls'] / denom,
        }
    return {'by_domain': rendered}


def run_tau2_minimal_repair_search(
    *,
    trajectories: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    results_json: str | Path,
    tau2_repo_dir: str | Path,
    search_config: SearchConfig,
    repair_backend: RepairGenerationBackend,
    timeout_seconds: int,
    continuation_mode: str = 'strict_replay',
    agent_llm: str | None = None,
    user_llm: str | None = None,
    agent_llm_args: dict[str, Any] | None = None,
    user_llm_args: dict[str, Any] | None = None,
) -> Tau2RepairSearchArtifacts:
    tau2_repo_dir = Path(tau2_repo_dir).expanduser().resolve()

    from VRSO.formal_experiments.benchmarks.tau2.repair_execution import (
        available_tool_schemas,
        build_failed_suffix_messages,
        build_prefix_messages,
        build_scripted_assistant_messages,
        build_scripted_user_messages,
        build_text_run_config,
        ensure_tau2_imports,
        get_failed_simulations_by_task_id,
        get_tasks_by_id,
        load_results,
        make_repair_task,
        run_repair_attempt,
        step_end_turn_idx,
        step_turn_idx,
        task_summary,
    )

    ensure_tau2_imports(tau2_repo_dir)

    candidate_by_task_id = {str(row.get('task_id')): row for row in candidate_rows}
    results = load_results(results_json)
    base_config = build_text_run_config(
        results=results,
        domain=str(trajectories[0].get('domain', 'telecom')) if trajectories else 'telecom',
        timeout_seconds=timeout_seconds,
    )
    if agent_llm:
        base_config.llm_agent = agent_llm
    if agent_llm_args:
        base_config.llm_args_agent = {
            **(base_config.llm_args_agent or {}),
            **agent_llm_args,
        }
    if user_llm:
        base_config.llm_user = user_llm
    if user_llm_args:
        base_config.llm_args_user = {
            **(base_config.llm_args_user or {}),
            **user_llm_args,
        }
    failed_simulations = get_failed_simulations_by_task_id(results)
    tasks_by_id = get_tasks_by_id(results)
    tool_schema_cache: dict[str, list[dict[str, Any]]] = {}

    output_rows: list[dict[str, Any]] = []
    attempt_rows: list[dict[str, Any]] = []

    for trajectory in trajectories:
        domain = str(trajectory.get('domain', 'unknown'))
        task_id = str(trajectory.get('task_id'))
        simulation = failed_simulations.get(task_id)
        task = tasks_by_id.get(task_id)
        candidate_row = candidate_by_task_id.get(task_id)
        if simulation is None or task is None or candidate_row is None:
            continue

        if domain not in tool_schema_cache:
            domain_config = base_config.model_copy(deep=True)
            domain_config.domain = domain
            domain_config.task_set_name = domain
            tool_schema_cache[domain] = available_tool_schemas(domain_config, task)

        candidate_span_starts = list(candidate_row.get('candidate_span_starts') or candidate_row.get('candidate_starts') or [])
        num_search_calls = 0
        best_result: dict[str, Any] | None = None

        for span_length in range(1, search_config.max_span_length_main + 1):
            if best_result is not None:
                break
            for candidate in candidate_span_starts:
                start_step = int(candidate['step_id'])
                end_step = start_step + span_length - 1
                steps = trajectory.get('steps') or []
                if start_step < 0 or end_step >= len(steps):
                    continue
                candidate_span = ContiguousSpan(start_step=start_step, span_length=span_length)
                start_turn_idx = step_turn_idx(trajectory, start_step)
                suffix_start_turn_idx = step_end_turn_idx(
                    trajectory,
                    end_step,
                ) + 1
                prefix_messages = build_prefix_messages(
                    simulation,
                    start_turn_idx=start_turn_idx,
                )
                branch_state = {
                    'candidate_span': candidate_span.to_dict(),
                    'candidate_span_start': start_step,
                    'candidate_span_length': span_length,
                    'prefix_messages': [message.model_dump(mode='json') for message in prefix_messages],
                    'failed_suffix_messages': build_failed_suffix_messages(
                        simulation,
                        start_turn_idx=start_turn_idx,
                    ),
                    'state_summary': trajectory.get('state_snapshots', [trajectory.get('state_summary', {})])[max(start_step - 1, 0)]
                    if trajectory.get('state_snapshots')
                    else trajectory.get('state_summary', {}),
                    'task_summary': task_summary(task),
                    'available_tools': tool_schema_cache[domain],
                }
                plans = repair_backend.generate_plans(
                    branch_state=branch_state,
                    trajectory=trajectory,
                    span_length=span_length,
                    beam_width=search_config.beam_width,
                )
                for plan_index, plan in enumerate(plans):
                    num_search_calls += 1
                    run_config = base_config.model_copy(deep=True)
                    run_config.domain = domain
                    run_config.task_set_name = domain
                    repaired_task = make_repair_task(task, prefix_messages=prefix_messages)
                    attempt = run_repair_attempt(
                        config=run_config,
                        task=repaired_task,
                        seed=simulation.seed,
                        repair_plan=plan,
                        scripted_user_messages=(
                            build_scripted_user_messages(
                                simulation,
                                start_turn_idx=suffix_start_turn_idx,
                            )
                            if continuation_mode == 'strict_replay'
                            else None
                        ),
                        scripted_assistant_suffix=(
                            build_scripted_assistant_messages(
                                simulation,
                                start_turn_idx=suffix_start_turn_idx,
                            )
                            if continuation_mode == 'strict_replay'
                            else None
                        ),
                        timeout_seconds=timeout_seconds,
                    )
                    attempt_row = {
                        'trajectory_id': trajectory.get('trajectory_id'),
                        'benchmark': trajectory.get('benchmark'),
                        'domain': domain,
                        'task_id': task_id,
                        'candidate_span': candidate_span.to_dict(),
                        'candidate_signals': candidate.get('signals', []),
                        'plan_index': plan_index,
                        'repair_plan': plan.to_dict(),
                        'reward': attempt.reward,
                        'recovered': attempt.recovered,
                        'termination_reason': attempt.termination_reason,
                        'simulation': attempt.simulation.model_dump(mode='json')
                        if attempt.simulation is not None
                        else None,
                        'error_message': attempt.error_message,
                    }
                    attempt_rows.append(attempt_row)
                    if attempt.recovered:
                        best_result = {
                            'trajectory_id': trajectory.get('trajectory_id'),
                            'benchmark': trajectory.get('benchmark'),
                            'domain': domain,
                            'task_id': task_id,
                            'minimal_recoverable_span': candidate_span.to_dict(),
                            'best_candidate_span_start': start_step,
                            'minimal_recoverable_span_length': span_length,
                            'recovered': True,
                            'max_span_length_budget': search_config.max_span_length_main,
                            'beam_width': search_config.beam_width,
                            'num_search_calls': num_search_calls,
                            'best_branch_trace': attempt.simulation.model_dump(mode='json'),
                            'best_repair_plan': plan.to_dict(),
                        }
                        break
                if best_result is not None:
                    break

        if best_result is None:
            best_result = {
                'trajectory_id': trajectory.get('trajectory_id'),
                'benchmark': trajectory.get('benchmark'),
                'domain': domain,
                'task_id': task_id,
                'minimal_recoverable_span': None,
                'best_candidate_span_start': None,
                'minimal_recoverable_span_length': None,
                'recovered': False,
                'max_span_length_budget': search_config.max_span_length_main,
                'beam_width': search_config.beam_width,
                'num_search_calls': num_search_calls,
                'best_branch_trace': None,
                'best_repair_plan': None,
            }
        output_rows.append(best_result)

    return Tau2RepairSearchArtifacts(
        trajectory_results=output_rows,
        attempt_results=attempt_rows,
    )
