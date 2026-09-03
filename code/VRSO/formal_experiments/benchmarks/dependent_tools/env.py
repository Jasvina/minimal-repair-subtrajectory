from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from typing import Any

from VRSO.formal_experiments.runtime.io.trajectory_schema import (
    TrajectoryStep,
    make_empty_trajectory,
)


ISSUE_TO_PATCH = {
    'slow_data': 'lift_data_throttle',
    'sim_lock': 'reset_sim_profile',
    'roaming_block': 'enable_roaming_profile',
    'mms_failure': 'refresh_mms_route',
}

SERVICES = ['mobile_line', 'tablet_line', 'hotspot_line', 'watch_line']
CUSTOMER_NAMES = ['Avery Chen', 'Blake Rivera', 'Casey Morgan', 'Devon Patel']


@dataclass(frozen=True)
class DependentToolTask:
    task_id: str
    customer_name: str
    customer_id: str
    target_service: str
    issue_type: str
    expected_patch: str
    service_catalog: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ToolActionTemplate:
    tool_name: str
    args: dict[str, Any]
    label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            'tool_name': self.tool_name,
            'args': deepcopy(self.args),
            'label': self.label,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> 'ToolActionTemplate':
        return cls(
            tool_name=str(payload['tool_name']),
            args=dict(payload.get('args') or {}),
            label=payload.get('label'),
        )


@dataclass
class ExecutedStep:
    template: ToolActionTemplate
    resolved_args: dict[str, Any]
    observation: dict[str, Any]
    state_before: dict[str, Any]
    state_after: dict[str, Any]

    @property
    def ok(self) -> bool:
        return bool(self.observation.get('ok'))

    def to_action_dict(self) -> dict[str, Any]:
        return {
            'tool_name': self.template.tool_name,
            'args': deepcopy(self.resolved_args),
            'label': self.template.label,
            'observation': deepcopy(self.observation),
        }


def make_task(index: int, *, seed_offset: int = 0) -> DependentToolTask:
    customer_name = CUSTOMER_NAMES[(index + seed_offset) % len(CUSTOMER_NAMES)]
    target_service = SERVICES[(index * 2 + seed_offset) % len(SERVICES)]
    issue_type = list(ISSUE_TO_PATCH)[(index * 3 + seed_offset) % len(ISSUE_TO_PATCH)]
    return DependentToolTask(
        task_id=f'dependent_tools_{index:05d}',
        customer_name=customer_name,
        customer_id=f'C{1000 + index:04d}',
        target_service=target_service,
        issue_type=issue_type,
        expected_patch=ISSUE_TO_PATCH[issue_type],
        service_catalog=list(SERVICES),
    )


def initial_state() -> dict[str, Any]:
    return {
        'customer_id': None,
        'selected_service': None,
        'ticket_counter': 0,
        'open_ticket_id': None,
        'ticket_service': None,
        'ticket_issue': None,
        'diagnostic_ticket_id': None,
        'diagnosed_issue': None,
        'staged_ticket_id': None,
        'staged_patch': None,
        'applied_ticket_id': None,
        'applied_patch': None,
        'verified_service': None,
        'closed_ticket_id': None,
        'notes': [],
        'errors': [],
    }


def build_correct_plan(task: DependentToolTask) -> list[ToolActionTemplate]:
    return [
        ToolActionTemplate(
            'lookup_customer',
            {'customer_name': '$task.customer_name'},
            label='lookup_customer',
        ),
        ToolActionTemplate(
            'select_service',
            {'service_name': '$task.target_service'},
            label='select_target_service',
        ),
        ToolActionTemplate(
            'create_ticket',
            {'service_name': '$task.target_service', 'issue_type': '$task.issue_type'},
            label='create_target_ticket',
        ),
        ToolActionTemplate(
            'run_diagnostics',
            {'ticket_id': '$state.open_ticket_id'},
            label='diagnose_ticket',
        ),
        ToolActionTemplate(
            'stage_patch',
            {'ticket_id': '$state.open_ticket_id', 'patch_code': '$task.expected_patch'},
            label='stage_correct_patch',
        ),
        ToolActionTemplate(
            'apply_patch',
            {'ticket_id': '$state.open_ticket_id'},
            label='apply_staged_patch',
        ),
        ToolActionTemplate(
            'verify_service',
            {'service_name': '$task.target_service'},
            label='verify_target_service',
        ),
        ToolActionTemplate(
            'close_ticket',
            {'ticket_id': '$state.open_ticket_id'},
            label='close_ticket',
        ),
    ]


def wrong_service(task: DependentToolTask) -> str:
    for service in task.service_catalog:
        if service != task.target_service:
            return service
    raise ValueError('task has no distractor service')


def wrong_patch(task: DependentToolTask) -> str:
    for patch in ISSUE_TO_PATCH.values():
        if patch != task.expected_patch:
            return patch
    raise ValueError('task has no distractor patch')


def wrong_issue(task: DependentToolTask) -> str:
    for issue_type in ISSUE_TO_PATCH:
        if issue_type != task.issue_type:
            return issue_type
    raise ValueError('task has no distractor issue')


def _resolve_value(value: Any, task: DependentToolTask, state: dict[str, Any]) -> Any:
    if not isinstance(value, str) or not value.startswith('$'):
        return value
    if value == '$task.customer_name':
        return task.customer_name
    if value == '$task.customer_id':
        return task.customer_id
    if value == '$task.target_service':
        return task.target_service
    if value == '$task.issue_type':
        return task.issue_type
    if value == '$task.expected_patch':
        return task.expected_patch
    if value.startswith('$state.'):
        return state.get(value.removeprefix('$state.'))
    raise ValueError(f'Unknown template value: {value}')


def resolve_args(
    template: ToolActionTemplate,
    task: DependentToolTask,
    state: dict[str, Any],
) -> dict[str, Any]:
    return {
        key: _resolve_value(value, task, state)
        for key, value in template.args.items()
    }


def _error(state: dict[str, Any], code: str, message: str) -> dict[str, Any]:
    state.setdefault('errors', []).append(code)
    return {'ok': False, 'code': code, 'message': message}


def execute_resolved_tool(
    state: dict[str, Any],
    task: DependentToolTask,
    tool_name: str,
    args: dict[str, Any],
) -> dict[str, Any]:
    if tool_name == 'lookup_customer':
        if args.get('customer_name') != task.customer_name:
            return _error(state, 'customer_not_found', 'Customer lookup used the wrong name.')
        state['customer_id'] = task.customer_id
        return {'ok': True, 'code': 'customer_found', 'customer_id': task.customer_id}

    if tool_name == 'select_service':
        service_name = args.get('service_name')
        if not state.get('customer_id'):
            return _error(state, 'missing_customer', 'Service selection requires a customer.')
        if service_name not in task.service_catalog:
            return _error(state, 'unknown_service', 'Selected service is not in the account.')
        state['selected_service'] = service_name
        return {'ok': True, 'code': 'service_selected', 'service_name': service_name}

    if tool_name == 'create_ticket':
        service_name = args.get('service_name')
        issue_type = args.get('issue_type')
        if not state.get('customer_id'):
            return _error(state, 'missing_customer', 'Ticket creation requires a customer.')
        if state.get('selected_service') != service_name:
            return _error(
                state,
                'service_context_mismatch',
                'Ticket service must match the currently selected service.',
            )
        if issue_type not in ISSUE_TO_PATCH:
            return _error(state, 'unknown_issue', 'Ticket issue has no patch mapping.')
        state['ticket_counter'] = int(state.get('ticket_counter') or 0) + 1
        ticket_id = f'T{state["ticket_counter"]:03d}'
        state['open_ticket_id'] = ticket_id
        state['ticket_service'] = service_name
        state['ticket_issue'] = issue_type
        return {
            'ok': True,
            'code': 'ticket_created',
            'ticket_id': ticket_id,
            'ticket_service': service_name,
            'ticket_issue': issue_type,
        }

    if tool_name == 'run_diagnostics':
        ticket_id = args.get('ticket_id')
        if ticket_id != state.get('open_ticket_id'):
            return _error(state, 'ticket_context_mismatch', 'Diagnostics used a stale ticket.')
        state['diagnostic_ticket_id'] = ticket_id
        state['diagnosed_issue'] = state.get('ticket_issue')
        return {
            'ok': True,
            'code': 'diagnostics_ready',
            'ticket_id': ticket_id,
            'diagnosed_issue': state.get('diagnosed_issue'),
        }

    if tool_name == 'stage_patch':
        ticket_id = args.get('ticket_id')
        patch_code = args.get('patch_code')
        if ticket_id != state.get('diagnostic_ticket_id'):
            return _error(state, 'missing_diagnostics', 'Patch staging requires diagnostics.')
        state['staged_ticket_id'] = ticket_id
        state['staged_patch'] = patch_code
        return {'ok': True, 'code': 'patch_staged', 'ticket_id': ticket_id, 'patch_code': patch_code}

    if tool_name == 'apply_patch':
        ticket_id = args.get('ticket_id')
        if ticket_id != state.get('staged_ticket_id'):
            return _error(state, 'missing_staged_patch', 'Apply requires a staged patch.')
        if state.get('ticket_service') != task.target_service:
            return _error(state, 'wrong_service_for_patch', 'Patch is bound to the wrong service.')
        if state.get('ticket_issue') != task.issue_type:
            return _error(state, 'wrong_issue_for_patch', 'Patch is bound to the wrong issue.')
        if state.get('staged_patch') != task.expected_patch:
            return _error(state, 'wrong_patch_code', 'Staged patch does not match the target issue.')
        state['applied_ticket_id'] = ticket_id
        state['applied_patch'] = state.get('staged_patch')
        return {'ok': True, 'code': 'patch_applied', 'ticket_id': ticket_id}

    if tool_name == 'verify_service':
        service_name = args.get('service_name')
        if service_name != state.get('selected_service'):
            return _error(state, 'selected_service_mismatch', 'Verification used the wrong selected service.')
        if service_name != state.get('ticket_service'):
            return _error(state, 'ticket_service_mismatch', 'Verification does not match ticket service.')
        if state.get('applied_ticket_id') != state.get('open_ticket_id'):
            return _error(state, 'patch_not_applied', 'No patch was applied to the open ticket.')
        state['verified_service'] = service_name
        return {'ok': True, 'code': 'service_verified', 'service_name': service_name}

    if tool_name == 'close_ticket':
        ticket_id = args.get('ticket_id')
        if ticket_id != state.get('open_ticket_id'):
            return _error(state, 'ticket_context_mismatch', 'Close used a stale ticket.')
        if state.get('verified_service') != task.target_service:
            return _error(state, 'unverified_service', 'Target service has not been verified.')
        state['closed_ticket_id'] = ticket_id
        return {'ok': True, 'code': 'ticket_closed', 'ticket_id': ticket_id}

    if tool_name == 'add_note':
        note_type = str(args.get('note_type') or 'note')
        state.setdefault('notes', []).append(note_type)
        return {'ok': True, 'code': 'note_added', 'note_type': note_type}

    return _error(state, 'unknown_tool', f'Unknown tool: {tool_name}')


def execute_template(
    state: dict[str, Any],
    task: DependentToolTask,
    template: ToolActionTemplate,
) -> ExecutedStep:
    before = deepcopy(state)
    args = resolve_args(template, task, state)
    observation = execute_resolved_tool(state, task, template.tool_name, args)
    return ExecutedStep(
        template=template,
        resolved_args=args,
        observation=observation,
        state_before=before,
        state_after=deepcopy(state),
    )


def execute_plan_templates(
    task: DependentToolTask,
    plan: list[ToolActionTemplate],
    *,
    initial: dict[str, Any] | None = None,
) -> tuple[list[ExecutedStep], dict[str, Any]]:
    state = deepcopy(initial) if initial is not None else initial_state()
    steps: list[ExecutedStep] = []
    for template in plan:
        steps.append(execute_template(state, task, template))
    return steps, state


def task_success(state: dict[str, Any], task: DependentToolTask) -> bool:
    return (
        state.get('closed_ticket_id') == state.get('open_ticket_id')
        and state.get('verified_service') == task.target_service
        and state.get('ticket_service') == task.target_service
        and state.get('ticket_issue') == task.issue_type
        and state.get('applied_patch') == task.expected_patch
    )


def failure_reason(state: dict[str, Any]) -> str | None:
    errors = state.get('errors') or []
    return str(errors[-1]) if errors else 'goal_not_satisfied'


def observation_summary(observation: dict[str, Any]) -> str:
    parts = [str(observation.get('code', 'unknown'))]
    if observation.get('message'):
        parts.append(str(observation['message']))
    return ': '.join(parts)


def executed_steps_to_trajectory(
    *,
    task: DependentToolTask,
    plan: list[ToolActionTemplate],
    steps: list[ExecutedStep],
    state: dict[str, Any],
    split: str,
    failure_type: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    trajectory = make_empty_trajectory(
        benchmark='dependent-tools',
        domain='dependent_tools',
        task_id=task.task_id,
        task_split=split,
        policy_model='synthetic_plan_policy',
        judge_model='deterministic_state_verifier',
        user_simulator_model=None,
    )
    messages: list[dict[str, Any]] = []
    for index, step in enumerate(steps):
        messages.append(
            {
                'role': 'assistant',
                'content': None,
                'tool_calls': [
                    {
                        'id': f'tool-{index}',
                        'name': step.template.tool_name,
                        'arguments': deepcopy(step.resolved_args),
                        'requestor': 'assistant',
                    }
                ],
                'turn_idx': index * 2,
            }
        )
        messages.append(
            {
                'role': 'tool',
                'content': json.dumps(step.observation, ensure_ascii=False),
                'error': not step.ok,
                'turn_idx': index * 2 + 1,
            }
        )
        trajectory.steps.append(
            TrajectoryStep(
                step_id=index,
                assistant_action={
                    'type': 'tool_call',
                    'content': None,
                    'valid': step.ok,
                    'turn_idx': index * 2,
                    'template_label': step.template.label,
                },
                tool_name=step.template.tool_name,
                tool_args=deepcopy(step.resolved_args),
                tool_result=deepcopy(step.observation),
                observation_summary=observation_summary(step.observation),
                state_before=deepcopy(step.state_before),
                state_after=deepcopy(step.state_after),
                error_signal=[] if step.ok else [str(step.observation.get('code', 'tool_error'))],
            )
        )
        trajectory.tool_calls.append(
            {
                'tool_call_id': f'tool-{index}',
                'tool_name': step.template.tool_name,
                'tool_args': deepcopy(step.resolved_args),
                'requestor': 'assistant',
            }
        )
        trajectory.tool_observations.append(
            {
                'tool_call_id': f'tool-{index}',
                'tool_name': step.template.tool_name,
                'error': not step.ok,
                'content': deepcopy(step.observation),
            }
        )
        trajectory.state_snapshots.append(deepcopy(step.state_after))
    success = task_success(state, task)
    trajectory.messages = messages
    trajectory.state_summary = deepcopy(state)
    trajectory.final_verdict = {
        'success': success,
        'failure_reason': None if success else failure_reason(state),
    }
    trajectory.success = success
    trajectory.failure_type = failure_type if not success else None
    trajectory.metadata = {
        'task': task.to_dict(),
        'plan_templates': [template.to_dict() for template in plan],
        'initial_state': initial_state(),
        **(metadata or {}),
    }
    return trajectory.to_dict()


def run_plan_as_trajectory(
    task: DependentToolTask,
    plan: list[ToolActionTemplate],
    *,
    split: str,
    failure_type: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    steps, state = execute_plan_templates(task, plan)
    return executed_steps_to_trajectory(
        task=task,
        plan=plan,
        steps=steps,
        state=state,
        split=split,
        failure_type=failure_type,
        metadata=metadata,
    )
