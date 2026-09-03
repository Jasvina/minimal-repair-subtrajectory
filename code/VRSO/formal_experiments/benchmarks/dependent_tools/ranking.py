from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from VRSO.formal_experiments.benchmarks.dependent_tools.env import (
    DependentToolTask,
    ToolActionTemplate,
    build_correct_plan,
)


@dataclass
class RankedStart:
    step_id: int
    score: float
    signals: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {'step_id': self.step_id, 'score': self.score, 'signals': self.signals}


def rank_dependent_tool_starts(row: dict[str, Any], *, top_k: int = 5) -> list[dict[str, Any]]:
    task = DependentToolTask(**row['task'])
    expected_plan = build_correct_plan(task)
    steps = (row.get('failed_trajectory') or {}).get('steps') or []
    ranked: list[RankedStart] = []
    for step in steps:
        step_id = int(step['step_id'])
        expected = expected_plan[step_id] if step_id < len(expected_plan) else None
        score, signals = score_failed_step(step, expected=expected, task=task)
        if score <= 0:
            continue
        ranked.append(RankedStart(step_id=step_id, score=score, signals=signals))
    ranked.sort(key=lambda item: (item.score, -item.step_id), reverse=True)
    return [item.to_dict() for item in ranked[:top_k]]


def score_failed_step(
    step: dict[str, Any],
    *,
    expected: ToolActionTemplate | None,
    task: DependentToolTask,
) -> tuple[float, list[str]]:
    tool_name = str(step.get('tool_name') or '')
    tool_args = dict(step.get('tool_args') or {})
    tool_result = dict(step.get('tool_result') or {})
    state_after = dict(step.get('state_after') or {})
    score = 0.0
    signals: list[str] = []

    if expected is not None and tool_name != expected.tool_name:
        score += 4.5
        signals.append('unexpected_tool')

    if tool_result.get('ok') is False:
        score += 2.0
        signals.append(str(tool_result.get('code') or 'tool_error'))

    if expected is not None:
        if tool_name == 'select_service' and tool_args.get('service_name') != task.target_service:
            score += 6.0
            signals.append('wrong_target_service')
        if tool_name == 'create_ticket':
            if tool_args.get('service_name') != task.target_service:
                score += 6.0
                signals.append('ticket_bound_to_wrong_service')
            if tool_args.get('issue_type') != task.issue_type:
                score += 4.0
                signals.append('ticket_bound_to_wrong_issue')
        if tool_name == 'run_diagnostics' and tool_result.get('code') != 'diagnostics_ready':
            score += 5.0
            signals.append('diagnostics_missing_or_stale')
        if tool_name == 'run_diagnostics' and state_after.get('diagnosed_issue') not in (None, task.issue_type):
            score += 3.0
            signals.append('diagnosed_wrong_issue')
        if tool_name == 'stage_patch' and tool_args.get('patch_code') != task.expected_patch:
            score += 6.0
            signals.append('wrong_patch_code')
        if tool_name == 'apply_patch' and tool_result.get('code') != 'patch_applied':
            score += 0.75
            signals.append('apply_dependency_broken')
        if tool_name == 'verify_service' and tool_result.get('code') != 'service_verified':
            score += 0.75
            signals.append('verify_dependency_broken')
        if tool_name == 'close_ticket' and tool_result.get('code') != 'ticket_closed':
            score += 0.5
            signals.append('close_dependency_broken')

    if tool_name in {'select_service', 'create_ticket'} and state_after.get('selected_service') not in (None, task.target_service):
        score += 1.5
        signals.append('state_selected_service_off_target')
    if tool_name == 'create_ticket' and state_after.get('ticket_service') not in (None, task.target_service):
        score += 1.5
        signals.append('state_ticket_service_off_target')
    if tool_name == 'create_ticket' and state_after.get('ticket_issue') not in (None, task.issue_type):
        score += 1.0
        signals.append('state_ticket_issue_off_target')
    if tool_name == 'stage_patch' and state_after.get('staged_patch') not in (None, task.expected_patch):
        score += 1.5
        signals.append('state_staged_patch_off_target')
    if tool_name == 'run_diagnostics' and state_after.get('diagnosed_issue') not in (None, task.issue_type):
        score += 1.0
        signals.append('state_diagnosed_issue_off_target')

    # Slight preference for earlier corruption points when multiple dependent states are already wrong.
    if signals and step.get('tool_name') in {'select_service', 'create_ticket', 'run_diagnostics', 'stage_patch'}:
        score += 0.25

    return score, signals
