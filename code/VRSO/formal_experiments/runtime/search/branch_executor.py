from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable


VerifierFn = Callable[[dict[str, Any]], dict[str, Any]]
PolicyFn = Callable[[dict[str, Any]], dict[str, Any]]
ActionExecutorFn = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]


@dataclass
class BranchRun:
    start_step: int
    prefix_steps: list[dict[str, Any]]
    repair_steps: list[dict[str, Any]] = field(default_factory=list)
    continuation: dict[str, Any] | None = None
    final_verdict: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            'start_step': self.start_step,
            'prefix_steps': self.prefix_steps,
            'repair_steps': self.repair_steps,
            'continuation': self.continuation,
            'final_verdict': self.final_verdict,
        }


def restore_prefix_state(trajectory: dict[str, Any], start_step: int) -> dict[str, Any]:
    snapshots = trajectory.get('state_snapshots', [])
    if start_step <= 0 or not snapshots:
        return deepcopy(trajectory.get('state_summary', {}))
    index = min(start_step - 1, len(snapshots) - 1)
    return deepcopy(snapshots[index])


def execute_repair_action(
    branch_state: dict[str, Any],
    action: dict[str, Any],
    executor: ActionExecutorFn,
) -> dict[str, Any]:
    return executor(deepcopy(branch_state), action)


def handoff_to_policy(branch_state: dict[str, Any], policy_fn: PolicyFn) -> dict[str, Any]:
    return policy_fn(deepcopy(branch_state))


def verify_final_outcome(branch_run: BranchRun, verifier: VerifierFn) -> dict[str, Any]:
    payload = branch_run.to_dict()
    verdict = verifier(payload)
    branch_run.final_verdict = verdict
    return verdict
