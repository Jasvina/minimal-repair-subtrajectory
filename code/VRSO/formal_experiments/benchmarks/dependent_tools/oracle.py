from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from VRSO.formal_experiments.benchmarks.dependent_tools.env import (
    DependentToolTask,
    ISSUE_TO_PATCH,
    ToolActionTemplate,
    build_correct_plan,
    execute_plan_templates,
    make_task,
    run_plan_as_trajectory,
    task_success,
    wrong_issue,
    wrong_patch,
    wrong_service,
)
from VRSO.formal_experiments.runtime.search.span import ContiguousSpan


@dataclass(frozen=True)
class FailureSpec:
    name: str
    start_step: int
    replacements: list[ToolActionTemplate]
    expected_min_h: int
    description: str

    @property
    def length(self) -> int:
        return len(self.replacements)


CORE_FAILURE_NAMES = [
    'bad_patch_only',
    'service_ticket_swap',
    'missing_diag_bad_patch',
    'service_ticket_diag_swap',
]

EXPANDED_FAILURE_NAMES = [
    *CORE_FAILURE_NAMES,
    'ticket_issue_diag_patch_swap',
    'service_ticket_issue_diag_patch_swap',
]

EXTENDED_FAILURE_NAMES = [
    *EXPANDED_FAILURE_NAMES,
    'late_ticket_reopen_notes',
]


def available_failure_names(failure_set: str = 'core') -> list[str]:
    if failure_set == 'core':
        return list(CORE_FAILURE_NAMES)
    if failure_set == 'expanded':
        return list(EXPANDED_FAILURE_NAMES)
    if failure_set == 'extended':
        return list(EXTENDED_FAILURE_NAMES)
    if failure_set == 'h4_only':
        return [
            'service_ticket_issue_diag_patch_swap',
        ]
    raise ValueError(f'Unknown failure set: {failure_set}')


def expected_failure_names() -> list[str]:
    return [
        'bad_patch_only',
        'service_ticket_swap',
        'missing_diag_bad_patch',
        'service_ticket_diag_swap',
        'ticket_issue_diag_patch_swap',
        'service_ticket_issue_diag_patch_swap',
        'late_ticket_reopen_notes',
    ]


def build_failure_spec(task: DependentToolTask, name: str) -> FailureSpec:
    distractor_service = wrong_service(task)
    distractor_issue = wrong_issue(task)
    distractor_patch = wrong_patch(task)
    distractor_issue_patch = ISSUE_TO_PATCH[distractor_issue]
    if name == 'bad_patch_only':
        return FailureSpec(
            name=name,
            start_step=4,
            replacements=[
                ToolActionTemplate(
                    'stage_patch',
                    {'ticket_id': '$state.open_ticket_id', 'patch_code': distractor_patch},
                    label='stage_wrong_patch',
                )
            ],
            expected_min_h=1,
            description='A single wrong patch code is staged after diagnostics.',
        )
    if name == 'service_ticket_swap':
        return FailureSpec(
            name=name,
            start_step=1,
            replacements=[
                ToolActionTemplate(
                    'select_service',
                    {'service_name': distractor_service},
                    label='select_wrong_service',
                ),
                ToolActionTemplate(
                    'create_ticket',
                    {'service_name': distractor_service, 'issue_type': '$task.issue_type'},
                    label='create_ticket_on_wrong_service',
                ),
            ],
            expected_min_h=2,
            description='The selected service and the ticket are both bound to a distractor service.',
        )
    if name == 'missing_diag_bad_patch':
        return FailureSpec(
            name=name,
            start_step=3,
            replacements=[
                ToolActionTemplate(
                    'add_note',
                    {'note_type': 'asked_customer_to_retry'},
                    label='log_note_instead_of_diagnostics',
                ),
                ToolActionTemplate(
                    'stage_patch',
                    {'ticket_id': '$state.open_ticket_id', 'patch_code': distractor_patch},
                    label='stage_patch_without_diagnostics',
                ),
            ],
            expected_min_h=2,
            description='Diagnostics are skipped and the staged patch is wrong.',
        )
    if name == 'service_ticket_diag_swap':
        return FailureSpec(
            name=name,
            start_step=1,
            replacements=[
                ToolActionTemplate(
                    'select_service',
                    {'service_name': distractor_service},
                    label='select_wrong_service',
                ),
                ToolActionTemplate(
                    'create_ticket',
                    {'service_name': distractor_service, 'issue_type': '$task.issue_type'},
                    label='create_ticket_on_wrong_service',
                ),
                ToolActionTemplate(
                    'add_note',
                    {'note_type': 'mistakenly_recorded_diagnostics'},
                    label='note_instead_of_diagnostics',
                ),
            ],
            expected_min_h=3,
            description='Service selection, ticket creation, and diagnostics are all corrupted.',
        )
    if name == 'ticket_issue_diag_patch_swap':
        return FailureSpec(
            name=name,
            start_step=2,
            replacements=[
                ToolActionTemplate(
                    'create_ticket',
                    {'service_name': '$task.target_service', 'issue_type': distractor_issue},
                    label='create_ticket_with_wrong_issue',
                ),
                ToolActionTemplate(
                    'run_diagnostics',
                    {'ticket_id': '$state.open_ticket_id'},
                    label='diagnose_wrong_issue_ticket',
                ),
                ToolActionTemplate(
                    'stage_patch',
                    {'ticket_id': '$state.open_ticket_id', 'patch_code': distractor_issue_patch},
                    label='stage_patch_for_wrong_issue',
                ),
            ],
            expected_min_h=3,
            description='The ticket issue, diagnostics, and patch are internally consistent but target the wrong issue.',
        )
    if name == 'service_ticket_issue_diag_patch_swap':
        return FailureSpec(
            name=name,
            start_step=1,
            replacements=[
                ToolActionTemplate(
                    'select_service',
                    {'service_name': distractor_service},
                    label='select_wrong_service',
                ),
                ToolActionTemplate(
                    'create_ticket',
                    {'service_name': distractor_service, 'issue_type': distractor_issue},
                    label='create_ticket_on_wrong_service_and_issue',
                ),
                ToolActionTemplate(
                    'run_diagnostics',
                    {'ticket_id': '$state.open_ticket_id'},
                    label='diagnose_wrong_service_issue_ticket',
                ),
                ToolActionTemplate(
                    'stage_patch',
                    {'ticket_id': '$state.open_ticket_id', 'patch_code': distractor_issue_patch},
                    label='stage_patch_for_wrong_service_issue',
                ),
            ],
            expected_min_h=4,
            description='Service, ticket issue, diagnostics, and staged patch form a wrong but coherent dependency chain.',
        )
    if name == 'late_ticket_reopen_notes':
        return FailureSpec(
            name=name,
            start_step=5,
            replacements=[
                ToolActionTemplate(
                    'create_ticket',
                    {'service_name': '$task.target_service', 'issue_type': '$task.issue_type'},
                    label='reopen_ticket_after_staging',
                ),
                ToolActionTemplate(
                    'add_note',
                    {'note_type': 'customer_called_back'},
                    label='note_after_late_reopen',
                ),
                ToolActionTemplate(
                    'add_note',
                    {'note_type': 'handoff_without_closure'},
                    label='second_note_after_late_reopen',
                ),
            ],
            expected_min_h=3,
            description='After a correct upstream chain, a late ticket reopen resets the open ticket and removes the apply-verify-close suffix.',
        )
    raise ValueError(f'Unknown failure template: {name}')


def build_failed_plan(
    task: DependentToolTask,
    failure_name: str,
) -> tuple[list[ToolActionTemplate], FailureSpec]:
    correct_plan = build_correct_plan(task)
    spec = build_failure_spec(task, failure_name)
    start = spec.start_step
    end = start + spec.length
    failed_plan = correct_plan[:start] + list(spec.replacements) + correct_plan[end:]
    return failed_plan, spec


def verify_repair_span_substitution(
    *,
    task: DependentToolTask,
    failed_plan: list[ToolActionTemplate],
    failure_span: ContiguousSpan,
    canonical_repair_span: ContiguousSpan,
    correct_plan: list[ToolActionTemplate] | None = None,
) -> dict[str, Any]:
    if failure_span.span_length != canonical_repair_span.span_length:
        return {
            'recovered': False,
            'final_state': None,
            'executed_actions': [],
            'branch_plan': None,
            'failure_reason': 'span_length_mismatch',
        }
    correct_plan = build_correct_plan(task) if correct_plan is None else correct_plan
    if failure_span.end_step >= len(failed_plan):
        return {
            'recovered': False,
            'final_state': None,
            'executed_actions': [],
            'branch_plan': None,
            'failure_reason': 'failure_span_out_of_range',
        }
    if canonical_repair_span.end_step >= len(correct_plan):
        return {
            'recovered': False,
            'final_state': None,
            'executed_actions': [],
            'branch_plan': None,
            'failure_reason': 'canonical_repair_span_out_of_range',
        }
    repair_plan = correct_plan[
        canonical_repair_span.start_step : canonical_repair_span.end_step + 1
    ]
    branch_plan = (
        failed_plan[: failure_span.start_step]
        + repair_plan
        + failed_plan[failure_span.end_step + 1 :]
    )
    steps, state = execute_plan_templates(task, branch_plan)
    return {
        'recovered': task_success(state, task),
        'final_state': state,
        'executed_actions': [step.to_action_dict() for step in steps],
        'branch_plan': [template.to_dict() for template in branch_plan],
    }


def search_minimal_recoverable_span(
    *,
    task: DependentToolTask,
    failed_plan: list[ToolActionTemplate],
    max_span_length: int = 4,
) -> dict[str, Any]:
    correct_plan = build_correct_plan(task)
    plan_len = len(failed_plan)
    search_calls = 0
    for span_length in range(1, max_span_length + 1):
        for failure_start_step in range(0, plan_len - span_length + 1):
            failure_span = ContiguousSpan(
                start_step=failure_start_step,
                span_length=span_length,
            )
            for repair_start_step in range(0, len(correct_plan) - span_length + 1):
                canonical_repair_span = ContiguousSpan(
                    start_step=repair_start_step,
                    span_length=span_length,
                )
                repair_plan = correct_plan[
                    repair_start_step : repair_start_step + span_length
                ]
                search_calls += 1
                attempt = verify_repair_span_substitution(
                    task=task,
                    failed_plan=failed_plan,
                    failure_span=failure_span,
                    canonical_repair_span=canonical_repair_span,
                    correct_plan=correct_plan,
                )
                if attempt['recovered']:
                    return {
                        'recovered': True,
                        'minimal_failure_span': failure_span.to_dict(),
                        'canonical_repair_span': canonical_repair_span.to_dict(),
                        'minimal_span_length': span_length,
                        'repair_plan': [template.to_dict() for template in repair_plan],
                        'num_search_calls': search_calls,
                        'attempt': attempt,
                    }
    return {
        'recovered': False,
        'minimal_failure_span': None,
        'canonical_repair_span': None,
        'minimal_span_length': None,
        'repair_plan': None,
        'num_search_calls': search_calls,
        'attempt': None,
    }


def build_example(
    index: int,
    *,
    split: str,
    failure_name: str,
    max_span_length: int = 4,
    seed_offset: int = 0,
) -> dict[str, Any]:
    task = make_task(index, seed_offset=seed_offset)
    correct_plan = build_correct_plan(task)
    failed_plan, spec = build_failed_plan(task, failure_name)
    failed_trajectory = run_plan_as_trajectory(
        task,
        failed_plan,
        split=split,
        failure_type=failure_name,
        metadata={
            'failure_template': spec.name,
            'failure_description': spec.description,
            'injected_window_start': spec.start_step,
            'injected_window_length': spec.length,
            'expected_min_span_length': spec.expected_min_h,
        },
    )
    oracle = search_minimal_recoverable_span(
        task=task,
        failed_plan=failed_plan,
        max_span_length=max_span_length,
    )
    return {
        'example_id': f'{split}_{index:05d}_{failure_name}',
        'split': split,
        'task': task.to_dict(),
        'failure_template': failure_name,
        'injected_window_start': spec.start_step,
        'injected_window_length': spec.length,
        'expected_min_span_length': spec.expected_min_h,
        'correct_plan': [template.to_dict() for template in correct_plan],
        'failed_plan': [template.to_dict() for template in failed_plan],
        'failed_trajectory': failed_trajectory,
        'oracle_repair_span': oracle,
    }


def generate_examples(
    *,
    count: int,
    split: str,
    seed: int = 0,
    max_span_length: int = 4,
    failure_set: str = 'core',
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    names = available_failure_names(failure_set)
    rows = []
    for index in range(count):
        failure_name = names[index % len(names)]
        if count > len(names):
            failure_name = rng.choice(names)
        rows.append(
            build_example(
                index,
                split=split,
                failure_name=failure_name,
                max_span_length=max_span_length,
                seed_offset=seed,
            )
        )
    return rows


def plan_from_dicts(rows: list[dict[str, Any]]) -> list[ToolActionTemplate]:
    return [ToolActionTemplate.from_dict(row) for row in rows]
