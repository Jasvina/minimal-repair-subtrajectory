from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
import uuid


@dataclass
class TrajectoryStep:
    step_id: int
    agent_thought: str | None = None
    assistant_action: dict[str, Any] | None = None
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_result: dict[str, Any] | None = None
    observation_summary: str | None = None
    state_before: dict[str, Any] | None = None
    state_after: dict[str, Any] | None = None
    error_signal: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrajectoryRecord:
    trajectory_id: str
    benchmark: str
    domain: str
    task_id: str
    task_split: str
    policy_model: str
    judge_model: str
    user_simulator_model: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    steps: list[TrajectoryStep] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_observations: list[dict[str, Any]] = field(default_factory=list)
    state_snapshots: list[dict[str, Any]] = field(default_factory=list)
    state_summary: dict[str, Any] = field(default_factory=dict)
    final_verdict: dict[str, Any] = field(default_factory=dict)
    success: bool = False
    failure_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload['steps'] = [step.to_dict() for step in self.steps]
        return payload


def make_trajectory_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def make_empty_trajectory(
    *,
    benchmark: str,
    domain: str,
    task_id: str,
    task_split: str,
    policy_model: str,
    judge_model: str,
    user_simulator_model: str | None = None,
) -> TrajectoryRecord:
    return TrajectoryRecord(
        trajectory_id=make_trajectory_id(benchmark),
        benchmark=benchmark,
        domain=domain,
        task_id=task_id,
        task_split=task_split,
        policy_model=policy_model,
        judge_model=judge_model,
        user_simulator_model=user_simulator_model,
    )


def validate_trajectory(payload: dict[str, Any]) -> list[str]:
    required = [
        'trajectory_id',
        'benchmark',
        'domain',
        'task_id',
        'task_split',
        'policy_model',
        'judge_model',
        'messages',
        'steps',
        'tool_calls',
        'tool_observations',
        'state_snapshots',
        'state_summary',
        'final_verdict',
        'success',
        'metadata',
    ]
    missing = [field for field in required if field not in payload]
    if 'steps' in payload and not isinstance(payload['steps'], list):
        missing.append('steps(list)')
    return missing
