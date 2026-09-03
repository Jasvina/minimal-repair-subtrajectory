from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from VRSO.formal_experiments.runtime.io.save_utils import load_jsonl, save_json, save_jsonl
from VRSO.formal_experiments.runtime.io.trajectory_schema import (
    TrajectoryStep,
    make_empty_trajectory,
    validate_trajectory,
)


def infer_success(raw: dict[str, Any]) -> bool:
    if raw.get("success") is not None:
        return bool(raw.get("success"))
    reward_info = raw.get("reward_info")
    if isinstance(reward_info, dict):
        reward = reward_info.get("reward")
        if isinstance(reward, (int, float)):
            return reward >= 1.0
    return False


def infer_failure_type(raw: dict[str, Any]) -> str | None:
    if raw.get('failure_type'):
        return str(raw['failure_type'])
    if raw.get('error'):
        return 'runtime_error'
    if raw.get('termination_reason'):
        return str(raw['termination_reason'])
    verdict = raw.get('final_verdict', {})
    if isinstance(verdict, dict) and verdict.get('reason'):
        return str(verdict['reason'])
    return None


def _extract_reasoning(message: dict[str, Any]) -> str | None:
    raw_data = message.get('raw_data')
    if not isinstance(raw_data, dict):
        return None
    choices = raw_data.get('choices')
    if not isinstance(choices, list):
        return None
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        payload = choice.get('message')
        if not isinstance(payload, dict):
            continue
        for key in ('reasoning_content',):
            value = payload.get(key)
            if value:
                return str(value)
        provider_fields = payload.get('provider_specific_fields')
        if isinstance(provider_fields, dict) and provider_fields.get('reasoning_content'):
            return str(provider_fields['reasoning_content'])
    return None


def _parse_tool_content(content: Any) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    if isinstance(content, list):
        return {'items': content}
    if content is None:
        return {}
    if not isinstance(content, str):
        return {'value': content}
    text = content.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {'text': text}
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list):
        return {'items': parsed}
    return {'value': parsed}


def _summarize_tool_result(tool_result: dict[str, Any]) -> str | None:
    if not tool_result:
        return None
    if 'text' in tool_result and len(tool_result) == 1:
        return str(tool_result['text'])[:240]
    keys = list(tool_result.keys())[:6]
    preview = ', '.join(keys)
    if 'items' in tool_result and isinstance(tool_result['items'], list):
        return f'items[{len(tool_result["items"])}]: {preview}'
    return preview


def _message_content(message: dict[str, Any]) -> str | None:
    content = message.get('content')
    if content is None:
        return None
    text = str(content).strip()
    return text or None


def _append_message_step(
    trajectory,
    *,
    message: dict[str, Any],
    state_summary: dict[str, Any],
) -> None:
    state_before = deepcopy(state_summary)
    step = TrajectoryStep(
        step_id=len(trajectory.steps),
        agent_thought=_extract_reasoning(message),
        assistant_action={
            'type': 'message',
            'content': _message_content(message),
            'valid': True,
            'turn_idx': message.get('turn_idx'),
        },
        observation_summary=_message_content(message),
        state_before=state_before,
        state_after=deepcopy(state_summary),
    )
    trajectory.steps.append(step)
    trajectory.state_snapshots.append(deepcopy(state_summary))


def _append_tool_step(
    trajectory,
    *,
    assistant_message: dict[str, Any],
    tool_call: dict[str, Any],
    tool_message: dict[str, Any] | None,
    state_summary: dict[str, Any],
) -> None:
    tool_name = tool_call.get('name')
    tool_args = tool_call.get('arguments') or {}
    tool_result = _parse_tool_content(tool_message.get('content') if tool_message else None)
    observation_summary = _summarize_tool_result(tool_result)
    error_signal: list[str] = []
    if tool_message is None:
        error_signal.append('missing_tool_observation')
    elif tool_message.get('error'):
        error_signal.append('tool_error')
    if isinstance(tool_result, dict) and tool_result.get('error'):
        error_signal.append('tool_result_error')

    state_before = deepcopy(state_summary)
    state_after = deepcopy(state_summary)
    latest_results = dict(state_after.get('latest_tool_results', {}))
    if tool_name:
        latest_results[str(tool_name)] = tool_result
    state_after['latest_tool_results'] = latest_results
    state_after['last_tool_name'] = tool_name
    state_after['last_tool_result'] = tool_result
    state_after['num_tool_calls'] = int(state_after.get('num_tool_calls', 0)) + 1

    step = TrajectoryStep(
        step_id=len(trajectory.steps),
        agent_thought=_extract_reasoning(assistant_message),
        assistant_action={
            'type': 'tool_call',
            'content': _message_content(assistant_message),
            'tool_call_id': tool_call.get('id'),
            'valid': not bool(tool_message and tool_message.get('error')),
            'turn_idx': assistant_message.get('turn_idx'),
        },
        tool_name=str(tool_name) if tool_name else None,
        tool_args=tool_args if isinstance(tool_args, dict) else {'value': tool_args},
        tool_result=tool_result,
        observation_summary=observation_summary,
        state_before=state_before,
        state_after=state_after,
        error_signal=error_signal,
    )
    trajectory.steps.append(step)
    trajectory.state_snapshots.append(deepcopy(state_after))
    state_summary.clear()
    state_summary.update(state_after)

    trajectory.tool_calls.append(
        {
            'tool_call_id': tool_call.get('id'),
            'tool_name': tool_name,
            'tool_args': tool_args,
            'requestor': tool_call.get('requestor'),
            'assistant_turn_idx': assistant_message.get('turn_idx'),
        }
    )
    if tool_message is not None:
        trajectory.tool_observations.append(
            {
                'tool_call_id': tool_call.get('id'),
                'tool_name': tool_name,
                'requestor': tool_message.get('requestor'),
                'turn_idx': tool_message.get('turn_idx'),
                'error': bool(tool_message.get('error')),
                'content': tool_result,
            }
        )


def _normalize_from_messages(
    raw: dict[str, Any],
    *,
    trajectory,
) -> None:
    messages = list(raw.get('messages', []))
    state_summary: dict[str, Any] = {
        'num_tool_calls': 0,
        'latest_tool_results': {},
    }
    trajectory.steps = []
    trajectory.tool_calls = []
    trajectory.tool_observations = []
    trajectory.state_snapshots = []

    index = 0
    while index < len(messages):
        message = messages[index]
        role = message.get('role')
        if role != 'assistant':
            index += 1
            continue
        tool_calls = list(message.get('tool_calls') or [])
        if tool_calls:
            tool_messages: list[dict[str, Any]] = []
            lookahead = index + 1
            while lookahead < len(messages) and messages[lookahead].get('role') == 'tool':
                tool_messages.append(messages[lookahead])
                lookahead += 1
            for call_index, tool_call in enumerate(tool_calls):
                tool_message = tool_messages[call_index] if call_index < len(tool_messages) else None
                _append_tool_step(
                    trajectory,
                    assistant_message=message,
                    tool_call=tool_call,
                    tool_message=tool_message,
                    state_summary=state_summary,
                )
            index = lookahead
            continue
        if _message_content(message):
            _append_message_step(
                trajectory,
                message=message,
                state_summary=state_summary,
            )
        index += 1

    trajectory.state_summary = deepcopy(state_summary)


def normalize_tau2_trajectory(
    raw: dict[str, Any],
    *,
    domain: str,
    task_split: str,
    policy_model: str,
    judge_model: str,
    user_simulator_model: str | None,
) -> dict[str, Any]:
    trajectory = make_empty_trajectory(
        benchmark='tau2-bench',
        domain=domain,
        task_id=str(raw.get('task_id', raw.get('id', 'unknown_task'))),
        task_split=task_split,
        policy_model=policy_model,
        judge_model=judge_model,
        user_simulator_model=user_simulator_model,
    )
    trajectory.messages = list(raw.get('messages', []))
    raw_steps = raw.get('steps', [])
    if raw_steps:
        trajectory.steps = []
        for index, step in enumerate(raw_steps):
            record = TrajectoryStep(
                step_id=index,
                agent_thought=step.get('agent_thought') or step.get('thought'),
                assistant_action=step.get('assistant_action') or step.get('action'),
                tool_name=step.get('tool_name'),
                tool_args=step.get('tool_args') or step.get('args'),
                tool_result=step.get('tool_result') or step.get('result'),
                observation_summary=step.get('observation_summary') or step.get('observation'),
                state_before=step.get('state_before'),
                state_after=step.get('state_after'),
                error_signal=list(step.get('error_signal', [])),
            )
            trajectory.steps.append(record)
        trajectory.tool_calls = list(raw.get('tool_calls', []))
        trajectory.tool_observations = list(raw.get('tool_observations', []))
        trajectory.state_snapshots = list(raw.get('state_snapshots', []))
        trajectory.state_summary = dict(raw.get('state_summary', {}))
    else:
        _normalize_from_messages(raw, trajectory=trajectory)
    success = infer_success(raw)
    trajectory.final_verdict = {
        'success': success,
        'termination_reason': raw.get('termination_reason'),
        'reward_info': raw.get("reward_info"),
    }
    trajectory.success = success
    trajectory.failure_type = infer_failure_type(raw)
    trajectory.metadata = {
        'raw_source': 'tau2',
        'raw_keys': sorted(raw.keys()),
        'num_messages': len(trajectory.messages),
        'num_extracted_steps': len(trajectory.steps),
    }
    return trajectory.to_dict()


def normalize_tau2_jsonl(
    *,
    input_path: str | Path,
    output_dir: str | Path,
    domain: str,
    task_split: str,
    policy_model: str,
    judge_model: str,
    user_simulator_model: str | None,
) -> dict[str, Any]:
    raw_rows = load_jsonl(input_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    normalized: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    parse_failures = 0
    missing_fields = 0
    for row in raw_rows:
        try:
            item = normalize_tau2_trajectory(
                row,
                domain=domain,
                task_split=task_split,
                policy_model=policy_model,
                judge_model=judge_model,
                user_simulator_model=user_simulator_model,
            )
        except Exception:
            parse_failures += 1
            continue
        missing = validate_trajectory(item)
        if missing:
            missing_fields += 1
        normalized.append(item)
        if not item.get('success'):
            failed.append(item)
    save_jsonl(output_path / 'normalized_trajectories.jsonl', normalized)
    save_jsonl(output_path / 'failed_trajectories.jsonl', failed)
    report = {
        'raw_count': len(raw_rows),
        'normalized_count': len(normalized),
        'failed_count': len(failed),
        'missing_field_rows': missing_fields,
        'parse_failures': parse_failures,
    }
    save_json(output_path / 'normalization_report.json', report)
    return report
