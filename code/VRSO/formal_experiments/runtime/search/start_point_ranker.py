from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


JudgeScoreFn = Callable[[dict[str, Any], dict[str, Any]], float]


@dataclass
class RankedStart:
    step_id: int
    score: float
    signals: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {'step_id': self.step_id, 'score': self.score, 'signals': self.signals}


def _has_empty_retrieval(step: dict[str, Any]) -> bool:
    result = step.get('tool_result') or {}
    return isinstance(result, dict) and result.get('items') == []


def _has_downstream_contradiction(step: dict[str, Any]) -> bool:
    text = ' '.join(str(part) for part in [step.get('observation_summary'), step.get('agent_thought')])
    keywords = ('contradiction', 'inconsistent', 'mismatch')
    return any(token in text.lower() for token in keywords)


def _text_blob(step: dict[str, Any]) -> str:
    assistant_action = step.get('assistant_action') or {}
    parts = [
        step.get('observation_summary'),
        step.get('agent_thought'),
        assistant_action.get('content') if isinstance(assistant_action, dict) else None,
    ]
    return ' '.join(str(part) for part in parts if part).lower()


def _is_stateful_write_tool(step: dict[str, Any]) -> bool:
    tool_name = str(step.get('tool_name') or '').lower()
    write_prefixes = (
        'update_',
        'cancel_',
        'toggle_',
        'set_',
        'change_',
        'modify_',
        'refuel_',
        'book_',
        'apply_',
        'enable_',
        'disable_',
    )
    return any(tool_name.startswith(prefix) for prefix in write_prefixes)


def _has_state_setting_cue(step: dict[str, Any]) -> bool:
    # Domain-agnostic mode: skip the keyword-based cue entirely.
    # Set VRSO_RANKER_DOMAIN_AGNOSTIC=1 to disable τ²-tuned keywords for ablation runs.
    import os
    if os.environ.get('VRSO_RANKER_DOMAIN_AGNOSTIC') == '1':
        return False
    text = _text_blob(step)
    keywords = (
        'roaming',
        'vpn',
        'airplane mode',
        'data saver',
        'network mode',
        'mobile data',
        'speed test',
        'data restriction',
        'upgrade',
        'cancel',
        'refund',
    )
    return any(token in text for token in keywords)


def _requests_user_side_action(step: dict[str, Any]) -> bool:
    text = _text_blob(step)
    patterns = (
        'please run',
        'can you try',
        'toggle it',
        'turn it off',
        'turn it on',
        'let me know what it shows',
    )
    return any(pattern in text for pattern in patterns)


def _observes_stateful_fields(step: dict[str, Any]) -> bool:
    tool_result = step.get('tool_result') or {}
    if not isinstance(tool_result, dict):
        return False
    # Domain-agnostic mode skips the τ²-specific field name check.
    import os
    if os.environ.get('VRSO_RANKER_DOMAIN_AGNOSTIC') == '1':
        return False
    interesting_fields = {
        'roaming_enabled',
        'data_used_gb',
        'data_limit_gb',
        'network_mode',
        'vpn_status',
        'airplane_mode',
        'data_saver_mode',
        'status',
        'cabin',
        'payment_history',
        'membership',
    }
    return bool(interesting_fields.intersection(tool_result.keys()))


def _has_unmet_communication_check(trajectory: dict[str, Any]) -> bool:
    final_verdict = trajectory.get('final_verdict') or {}
    reward_info = final_verdict.get('reward_info') or {}
    communicate_checks = reward_info.get('communicate_checks') or []
    return any(not bool(check.get('met')) for check in communicate_checks if isinstance(check, dict))


def _is_late_assistant_message(step: dict[str, Any], *, total_steps: int) -> bool:
    assistant_action = step.get('assistant_action') or {}
    if step.get('tool_name') is not None:
        return False
    if not isinstance(assistant_action, dict):
        return False
    if assistant_action.get('type') != 'message':
        return False
    return int(step.get('step_id', -1)) >= max(total_steps - 2, 0)


def collect_heuristic_signals(step: dict[str, Any]) -> list[str]:
    signals: list[str] = []
    tool_result = step.get('tool_result') or {}
    assistant_action = step.get('assistant_action') or {}
    if isinstance(tool_result, dict) and tool_result.get('error'):
        signals.append('tool_error')
    if isinstance(assistant_action, dict) and assistant_action.get('valid') is False:
        signals.append('invalid_argument')
    if _has_empty_retrieval(step):
        signals.append('empty_retrieval')
    if 'policy_violation' in step.get('error_signal', []):
        signals.append('policy_violation')
    if _has_downstream_contradiction(step):
        signals.append('downstream_contradiction')
    if step.get('tool_name') and not step.get('observation_summary'):
        signals.append('observation_unused_but_needed')
    if step.get('tool_name'):
        signals.append('stateful_tool_interaction')
    if _is_stateful_write_tool(step):
        signals.append('stateful_write')
    if _observes_stateful_fields(step):
        signals.append('stateful_observation')
    if _has_state_setting_cue(step):
        signals.append('state_setting_cue')
    if _requests_user_side_action(step):
        signals.append('user_action_request')
    if step.get('state_before') != step.get('state_after') and step.get('tool_name') is None:
        signals.append('state_mutation_then_wrong_followup')
    return signals


def rank_candidate_starts(
    trajectory: dict[str, Any],
    *,
    top_k: int = 5,
    judge_score_fn: JudgeScoreFn | None = None,
    heuristic_weight: float = 0.6,
    judge_weight: float = 0.4,
) -> list[dict[str, Any]]:
    ranked: list[RankedStart] = []
    total_steps = max(len(trajectory.get('steps', [])), 1)
    unmet_communication = _has_unmet_communication_check(trajectory)
    for step in trajectory.get('steps', []):
        signals = collect_heuristic_signals(step)
        if unmet_communication and _is_late_assistant_message(step, total_steps=total_steps):
            signals.append('communication_gap')
        heuristic_score = min(len(signals) / 4.0, 1.0)
        if 'communication_gap' in signals:
            heuristic_score = max(heuristic_score, 0.9)
        if signals and int(step['step_id']) >= int(total_steps * 0.6):
            heuristic_score = min(1.0, heuristic_score + 0.1)
        judge_score = judge_score_fn(step, trajectory) if judge_score_fn else 0.0
        score = heuristic_weight * heuristic_score + judge_weight * judge_score
        if score <= 0:
            continue
        ranked.append(RankedStart(step_id=int(step['step_id']), score=score, signals=signals))
    ranked.sort(key=lambda item: item.score, reverse=True)
    return [item.to_dict() for item in ranked[:top_k]]
