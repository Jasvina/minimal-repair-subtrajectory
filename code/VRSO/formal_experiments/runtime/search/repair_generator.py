from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import os
import time
from typing import Any, Protocol

import requests

from VRSO.formal_experiments.runtime.search.start_point_ranker import collect_heuristic_signals

DEFAULT_API_BASE_URL = 'https://api.openai.com/v1'
DEFAULT_REPAIR_MODEL = 'us.anthropic.claude-sonnet-4-20250514-v1:0'


@dataclass
class RepairPlan:
    steps: list['RepairCandidate']
    rationale: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            'steps': [step.to_dict() for step in self.steps],
            'rationale': self.rationale,
        }


@dataclass
class RepairCandidate:
    action_type: str
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    message: str | None = None
    rationale: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            'action_type': self.action_type,
            'tool_name': self.tool_name,
            'tool_args': self.tool_args,
            'message': self.message,
            'rationale': self.rationale,
        }


class RepairGenerationBackend(Protocol):
    def generate_plans(
        self,
        *,
        branch_state: dict[str, Any],
        trajectory: dict[str, Any],
        span_length: int,
        beam_width: int,
    ) -> list[RepairPlan]:
        ...


class StaticRepairBackend:
    def generate_plans(
        self,
        *,
        branch_state: dict[str, Any],
        trajectory: dict[str, Any],
        span_length: int,
        beam_width: int,
    ) -> list[RepairPlan]:
        base_message = 'Review the local failed context and regenerate the next repair action in the candidate span.'
        return [
            RepairPlan(
                steps=[
                    RepairCandidate(
                        action_type='message',
                        message=base_message,
                        rationale=f'static fallback repair step {step_index + 1} of {span_length}',
                    )
                    for step_index in range(span_length)
                ],
                rationale=f'static fallback candidate {index + 1} for span length {span_length}',
            )
            for index in range(beam_width)
        ]


def _safe_json(value: Any, *, limit: int | None = None) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    if limit is not None and len(text) > limit:
        return text[:limit] + '\n...'
    return text


def _render_step_window(
    steps: list[dict[str, Any]],
    *,
    center_step: int | None,
    before: int = 3,
    after: int = 4,
) -> str:
    if not steps:
        return '(empty)'
    if center_step is None:
        window = steps[-(before + after + 1) :]
    else:
        lo = max(center_step - before, 0)
        hi = min(center_step + after + 1, len(steps))
        window = steps[lo:hi]
    rendered: list[str] = []
    for step in window:
        payload = {
            'step_id': step.get('step_id'),
            'tool_name': step.get('tool_name'),
            'tool_args': step.get('tool_args'),
            'tool_result': step.get('tool_result'),
            'observation_summary': step.get('observation_summary'),
            'assistant_action': step.get('assistant_action'),
            'signals': collect_heuristic_signals(step),
            'error_signal': step.get('error_signal'),
        }
        rendered.append(_safe_json(payload, limit=1200))
    return '\n\n'.join(rendered)


def _render_history_for_prompt(messages: list[dict[str, Any]], *, limit: int = 10) -> str:
    snippet = messages[-limit:]
    rows: list[dict[str, Any]] = []
    for message in snippet:
        rows.append(
            {
                'role': message.get('role'),
                'turn_idx': message.get('turn_idx'),
                'content': message.get('content'),
                'tool_calls': message.get('tool_calls'),
                'error': message.get('error'),
            }
        )
    return _safe_json(rows, limit=5000)


def _render_required_actions(task_summary: dict[str, Any] | None) -> str:
    if not isinstance(task_summary, dict):
        return '[]'
    rows: list[dict[str, Any]] = []
    for index, action in enumerate(task_summary.get('required_actions') or []):
        if not isinstance(action, dict):
            continue
        rows.append(
            {
                'index': index,
                'requestor': action.get('requestor'),
                'name': action.get('name'),
                'arguments': action.get('arguments') or {},
            }
        )
    return _safe_json(rows, limit=3500)


def _message_tool_names(messages: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for message in messages:
        for call in message.get('tool_calls') or []:
            if isinstance(call, dict) and isinstance(call.get('name'), str):
                names.append(call['name'])
    return names


def _tool_call_counts_by_signature(messages: list[dict[str, Any]]) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for message in messages:
        for call in message.get('tool_calls') or []:
            if not isinstance(call, dict) or not isinstance(call.get('name'), str):
                continue
            args = call.get('arguments') or {}
            counts[(call['name'], json.dumps(args, sort_keys=True, default=str))] += 1
    return counts


def _render_required_action_progress(branch_state: dict[str, Any]) -> str:
    task_summary = branch_state.get('task_summary')
    if not isinstance(task_summary, dict):
        return '[]'

    messages = list(branch_state.get('prefix_messages') or [])
    messages.extend(branch_state.get('failed_suffix_messages') or [])
    observed_tool_names = set(_message_tool_names(messages))
    observed_tool_counts = _tool_call_counts_by_signature(messages)

    rows: list[dict[str, Any]] = []
    for index, action in enumerate(task_summary.get('required_actions') or []):
        if not isinstance(action, dict):
            continue
        name = str(action.get('name') or '')
        args = action.get('arguments') or {}
        signature = (name, json.dumps(args, sort_keys=True, default=str))
        rows.append(
            {
                'index': index,
                'requestor': action.get('requestor'),
                'name': name,
                'arguments': args,
                'observed_in_prefix_or_failed_suffix': (
                    bool(observed_tool_counts[signature])
                    if args
                    else name in observed_tool_names
                ),
            }
        )
    return _safe_json(rows, limit=4500)


def _strip_code_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith('```'):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith('```'):
            lines = lines[1:]
        if lines and lines[-1].strip() == '```':
            lines = lines[:-1]
        cleaned = '\n'.join(lines).strip()
    return cleaned


def _available_tool_names(branch_state: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for tool in branch_state.get('available_tools') or []:
        if isinstance(tool, dict) and isinstance(tool.get('name'), str):
            names.append(str(tool['name']))
    return sorted(set(names))


def _coerce_tool_args(value: Any) -> dict[str, Any] | None:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


class LLMRepairBackend:
    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_REPAIR_MODEL,
        base_url: str = DEFAULT_API_BASE_URL,
        temperature: float = 0.2,
        timeout_seconds: int = 90,
        max_tokens: int | None = None,
        max_validation_retries: int = 1,
        max_request_retries: int = 3,
        request_retry_sleep_seconds: float = 2.0,
    ) -> None:
        import os
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        # Allow env-var override for budget-restricted ablations (e.g. mt=1400).
        # Default is 4000 if neither env var nor explicit arg given.
        if max_tokens is None:
            env_val = os.environ.get('VRSO_REPAIR_MAX_TOKENS')
            max_tokens = int(env_val) if env_val else 4000
        self.max_tokens = max_tokens
        self.max_validation_retries = max_validation_retries
        self.max_request_retries = max_request_retries
        self.request_retry_sleep_seconds = request_retry_sleep_seconds

    @classmethod
    def from_env(cls) -> 'LLMRepairBackend':
        api_key = (
            os.getenv('VRSO_REPAIR_API_KEY')
            or os.getenv('OPENAI_API_KEY')
            or os.getenv('AIHUB_API_KEY')
        )
        if not api_key:
            raise RuntimeError(
                'No repair API key found. Set VRSO_REPAIR_API_KEY or OPENAI_API_KEY.'
            )
        model = os.getenv('VRSO_REPAIR_MODEL', DEFAULT_REPAIR_MODEL)
        base_url = os.getenv('VRSO_REPAIR_BASE_URL', DEFAULT_API_BASE_URL)
        return cls(api_key=api_key, model=model, base_url=base_url)

    def _build_prompt(
        self,
        *,
        branch_state: dict[str, Any],
        trajectory: dict[str, Any],
        span_length: int,
        beam_width: int,
    ) -> str:
        steps = trajectory.get('steps', [])
        candidate_span = branch_state.get('candidate_span') or {}
        candidate_span_start = branch_state.get('candidate_span_start')
        available_tool_names = _available_tool_names(branch_state)
        task_summary = branch_state.get('task_summary')
        task_context = {
            'benchmark': trajectory.get('benchmark'),
            'domain': trajectory.get('domain'),
            'task_id': trajectory.get('task_id'),
            'failure_type': trajectory.get('failure_type'),
            'final_verdict': trajectory.get('final_verdict'),
            'task_summary': task_summary,
            'available_tool_names': available_tool_names,
            'available_tools': branch_state.get('available_tools'),
        }
        return f"""
You are generating repair plans for a failed tau2-bench customer-service trajectory.

Goal:
- Propose exactly {beam_width} distinct repair plans.
- Each repair plan must contain exactly {span_length} assistant turns.
- The plan should repair a local contiguous candidate span, not an arbitrary global rewrite.
- Each assistant turn must be either:
  1. a message to the user, or
  2. a tool call by the assistant.
- Do not output user responses or tool results.
- Prefer concise, goal-directed repairs that can restore the downstream suffix quickly.
- Use only the listed tools.
- Tool calls must use one of these exact tool names: {', '.join(available_tool_names) or '(none)'}.
- If no exact listed tool can do the desired operation, emit a user-facing message instead of inventing a tool.
- Stay policy-compliant and do not invent capabilities.
- The official evaluator checks the required-action checklist below. Missing a required action usually means failure even if the conversation sounds helpful.
- For required actions with requestor="assistant", prefer the exact assistant tool call with the listed arguments when that action is still missing.
- For required actions with requestor="user", do not tell the user to run a function name or code block. Emit a natural, step-by-step instruction that will cause the user simulator to perform that exact action.
- Use the required-action progress table to avoid repeating actions that already appear in the prefix or failed suffix.
- Prefer the earliest still-missing required action over exploratory account checks unless the exploratory check is itself required.
- If span_length > 1, use the extra turns to complete a short required-action sequence rather than repeating diagnosis.

Output format:
Return JSON only, with this schema:
{{
  "plans": [
    {{
      "rationale": "...",
      "steps": [
        {{
          "action_type": "message" | "tool_call",
          "message": "...",
          "tool_name": "...",
          "tool_args": {{}},
          "rationale": "..."
        }}
      ]
    }}
  ]
}}

Task context:
{_safe_json(task_context, limit=6000)}

Official required-action checklist:
{_render_required_actions(task_summary)}

Required-action progress from prefix plus failed suffix:
{_render_required_action_progress(branch_state)}

Recovered prefix history:
{_render_history_for_prompt(branch_state.get('prefix_messages', []), limit=12)}

Candidate local repair span:
{_safe_json(candidate_span, limit=1200)}

Local failed context around the candidate span:
{_render_step_window(steps, center_step=candidate_span_start)}

Recent failed suffix:
{_render_history_for_prompt(branch_state.get('failed_suffix_messages', []), limit=10)}

Current branch state summary:
{_safe_json(branch_state.get('state_summary', {}), limit=2500)}
""".strip()

    def _request(self, prompt: str) -> dict[str, Any]:
        payload = {
            'model': self.model,
            'messages': [
                {'role': 'system', 'content': 'You are a precise JSON-only repair planner.'},
                {'role': 'user', 'content': prompt},
            ],
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
        }
        retryable_statuses = {408, 409, 425, 429, 500, 502, 503, 504}
        last_error: Exception | None = None
        for attempt_index in range(self.max_request_retries + 1):
            try:
                response = requests.post(
                    self.base_url,
                    json=payload,
                    headers={
                        'Content-Type': 'application/json',
                        'Authorization': f'Bearer {self.api_key}',
                    },
                    timeout=self.timeout_seconds,
                )
                if response.status_code in retryable_statuses:
                    response.raise_for_status()
                response.raise_for_status()
                body = response.json()
                if 'choices' not in body:
                    raise RuntimeError(
                        'API response missing choices field. '
                        f'Response: {json.dumps(body, ensure_ascii=False)[:500]}'
                    )
                if not body['choices']:
                    raise RuntimeError(
                        'API response has empty choices. '
                        f'Response: {json.dumps(body, ensure_ascii=False)[:500]}'
                    )
                content = body['choices'][0]['message']['content']
                cleaned = _strip_code_fence(content)
                return json.loads(cleaned)
            except Exception as exc:
                last_error = exc
                should_retry = True
                if isinstance(exc, requests.HTTPError):
                    status_code = exc.response.status_code if exc.response is not None else None
                    should_retry = status_code in retryable_statuses
                if not should_retry or attempt_index >= self.max_request_retries:
                    break
                time.sleep(self.request_retry_sleep_seconds * (2 ** attempt_index))
        raise RuntimeError(f'LLM repair request failed after retries: {last_error}') from last_error

    def _parse_valid_plan(
        self,
        raw_plan: dict[str, Any],
        *,
        span_length: int,
        valid_tool_names: set[str],
        fallback_rationale: str,
    ) -> tuple[RepairPlan | None, list[str]]:
        raw_steps = raw_plan.get('steps', [])
        if not isinstance(raw_steps, list):
            return None, ['plan.steps is not a list']
        if len(raw_steps) < span_length:
            return None, [f'plan has {len(raw_steps)} steps, expected {span_length}']

        invalid_reasons: list[str] = []
        steps: list[RepairCandidate] = []
        for raw_step in raw_steps[:span_length]:
            if not isinstance(raw_step, dict):
                invalid_reasons.append('step is not an object')
                continue
            action_type = str(raw_step.get('action_type') or 'message')
            if action_type in {'tool', 'function_call'}:
                action_type = 'tool_call'
            if action_type not in {'message', 'tool_call'}:
                invalid_reasons.append(f'invalid action_type={action_type}')
                continue

            if action_type == 'tool_call':
                tool_name = raw_step.get('tool_name')
                if not isinstance(tool_name, str) or tool_name not in valid_tool_names:
                    invalid_reasons.append(f'invalid tool_name={tool_name!r}')
                    continue
                tool_args = _coerce_tool_args(raw_step.get('tool_args'))
                if tool_args is None:
                    invalid_reasons.append(f'invalid tool_args for tool_name={tool_name!r}')
                    continue
                steps.append(
                    RepairCandidate(
                        action_type='tool_call',
                        tool_name=tool_name,
                        tool_args=tool_args,
                        rationale=raw_step.get('rationale'),
                    )
                )
                continue

            message = raw_step.get('message')
            if not isinstance(message, str) or not message.strip():
                invalid_reasons.append('message step missing non-empty message')
                continue
            steps.append(
                RepairCandidate(
                    action_type='message',
                    message=message.strip(),
                    rationale=raw_step.get('rationale'),
                )
            )

        if invalid_reasons or len(steps) != span_length:
            return None, invalid_reasons or [f'parsed {len(steps)} valid steps']
        return (
            RepairPlan(
                steps=steps,
                rationale=raw_plan.get('rationale') or fallback_rationale,
            ),
            [],
        )

    def _validation_retry_prompt(
        self,
        prompt: str,
        *,
        invalid_reasons: Counter[str],
        valid_tool_names: set[str],
        valid_plan_count: int,
        beam_width: int,
    ) -> str:
        reasons = '\n'.join(
            f'- {reason}: {count}' for reason, count in invalid_reasons.most_common(8)
        )
        return f"""
{prompt}

Validation feedback from the previous JSON:
- Accepted valid plans so far: {valid_plan_count}/{beam_width}
- Rejected plan reasons:
{reasons or '- no valid plans returned'}

Regenerate the missing plans now. Use only exact tool names from this set:
{_safe_json(sorted(valid_tool_names))}

Do not use near-synonyms such as get_device_status, get_status_bar, get_line_details,
or check_data_usage unless they appear exactly in the valid tool-name set.
If the exact tool is unavailable, write a concise assistant message instead.
""".strip()

    def generate_plans(
        self,
        *,
        branch_state: dict[str, Any],
        trajectory: dict[str, Any],
        span_length: int,
        beam_width: int,
    ) -> list[RepairPlan]:
        prompt = self._build_prompt(
            branch_state=branch_state,
            trajectory=trajectory,
            span_length=span_length,
            beam_width=beam_width,
        )
        valid_tool_names = set(_available_tool_names(branch_state))
        plans: list[RepairPlan] = []
        invalid_reasons: Counter[str] = Counter()
        request_prompt = prompt
        for attempt_index in range(self.max_validation_retries + 1):
            try:
                parsed = self._request(request_prompt)
            except Exception as exc:
                invalid_reasons[f'request failed: {type(exc).__name__}'] += 1
                break
            raw_plans = parsed.get('plans', [])
            if not isinstance(raw_plans, list):
                invalid_reasons['response.plans is not a list'] += 1
                raw_plans = []
            for plan_index, raw_plan in enumerate(raw_plans):
                if len(plans) >= beam_width:
                    break
                if not isinstance(raw_plan, dict):
                    invalid_reasons['plan is not an object'] += 1
                    continue
                plan, plan_errors = self._parse_valid_plan(
                    raw_plan,
                    span_length=span_length,
                    valid_tool_names=valid_tool_names,
                    fallback_rationale=f'plan_{plan_index + 1}',
                )
                if plan is None:
                    invalid_reasons.update(plan_errors)
                    continue
                plans.append(plan)
            if len(plans) >= beam_width:
                break
            if attempt_index >= self.max_validation_retries:
                break
            request_prompt = self._validation_retry_prompt(
                prompt,
                invalid_reasons=invalid_reasons,
                valid_tool_names=valid_tool_names,
                valid_plan_count=len(plans),
                beam_width=beam_width,
            )
        return plans[:beam_width]
