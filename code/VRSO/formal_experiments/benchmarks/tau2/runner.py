from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Protocol

from VRSO.formal_experiments.runtime.io.save_utils import load_json, save_json, save_jsonl


@dataclass
class Tau2RunConfig:
    domain: str
    task_limit: int
    task_split: str
    policy_model: str
    user_simulator_model: str
    output_dir: str
    policy_model_args: dict[str, Any] | None = None
    user_simulator_model_args: dict[str, Any] | None = None
    max_concurrency: int | None = None
    timeout_seconds: int | None = None
    benchmark_name: str = 'tau2-bench'
    num_trials: int = 1
    save_to: str | None = None


class Tau2Adapter(Protocol):
    def run_tasks(self, config: Tau2RunConfig) -> list[dict[str, Any]]:
        ...


def compute_run_metadata(config: Tau2RunConfig, raw_trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    success_count = sum(1 for item in raw_trajectories if _trajectory_success(item))
    failure_count = len(raw_trajectories) - success_count
    total_steps = sum(_trajectory_step_count(item) for item in raw_trajectories)
    total_tool_calls = sum(_trajectory_tool_call_count(item) for item in raw_trajectories)
    denom = max(len(raw_trajectories), 1)
    return {
        'benchmark': config.benchmark_name,
        'domain': config.domain,
        'task_limit': config.task_limit,
        'task_split': config.task_split,
        'policy_model': config.policy_model,
        'user_simulator_model': config.user_simulator_model,
        'num_trajectories': len(raw_trajectories),
        'success_count': success_count,
        'failure_count': failure_count,
        'avg_trajectory_length': total_steps / denom,
        'avg_tool_calls': total_tool_calls / denom,
    }


def run_tau2_pilot(config: Tau2RunConfig, adapter: Tau2Adapter) -> dict[str, Any]:
    raw_trajectories = adapter.run_tasks(config)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(output_dir / 'raw_trajectories.jsonl', raw_trajectories)
    metadata = compute_run_metadata(config, raw_trajectories)
    save_json(output_dir / 'run_metadata.json', metadata)
    return metadata


def _coerce_simulation_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ('simulations', 'results', 'items'):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [payload]
    raise TypeError(f'Unsupported tau2 results payload type: {type(payload)!r}')


def _trajectory_success(row: dict[str, Any]) -> bool:
    reward_info = row.get('reward_info')
    if isinstance(reward_info, dict):
        reward = reward_info.get('reward')
        if isinstance(reward, (int, float)):
            return reward >= 1.0
    return bool(row.get('success'))


def _trajectory_step_count(row: dict[str, Any]) -> int:
    if isinstance(row.get('steps'), list):
        return len(row['steps'])
    if isinstance(row.get('messages'), list):
        return len(row['messages'])
    if isinstance(row.get('ticks'), list):
        return len(row['ticks'])
    return int(row.get('num_steps', 0))


def _trajectory_tool_calls(row: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(row.get('tool_calls'), list):
        return [item for item in row['tool_calls'] if isinstance(item, dict)]
    flattened: list[dict[str, Any]] = []
    messages = row.get('messages')
    if not isinstance(messages, list):
        return flattened
    for message in messages:
        if not isinstance(message, dict):
            continue
        tool_calls = message.get('tool_calls')
        if isinstance(tool_calls, list):
            flattened.extend(item for item in tool_calls if isinstance(item, dict))
    return flattened


def _trajectory_tool_call_count(row: dict[str, Any]) -> int:
    return len(_trajectory_tool_calls(row))


class Tau2LocalCliAdapter:
    def __init__(self, repo_dir: str | Path) -> None:
        self.repo_dir = Path(repo_dir).expanduser().resolve()

    def _save_to_name(self, config: Tau2RunConfig) -> str:
        if config.save_to:
            return config.save_to
        return f'vrso_tau2_{config.domain}_{config.task_split}_{config.task_limit}'

    def _results_path(self, save_to: str) -> Path:
        return self.repo_dir / 'data' / 'simulations' / save_to / 'results.json'

    def run_tasks(self, config: Tau2RunConfig) -> list[dict[str, Any]]:
        if not self.repo_dir.exists():
            raise FileNotFoundError(f'tau2 repo directory not found: {self.repo_dir}')
        if not (self.repo_dir / 'pyproject.toml').exists():
            raise FileNotFoundError(
                f'Expected tau2 repo with pyproject.toml at {self.repo_dir}, but it was missing.'
            )
        save_to = self._save_to_name(config)
        command = [
            'uv',
            'run',
            'tau2',
            'run',
            '--domain',
            config.domain,
            '--agent-llm',
            config.policy_model,
            '--user-llm',
            config.user_simulator_model,
            '--num-trials',
            str(config.num_trials),
            '--num-tasks',
            str(config.task_limit),
            '--task-split-name',
            config.task_split,
            '--save-to',
            save_to,
            '--auto-resume',
        ]
        if config.policy_model_args:
            command.extend(['--agent-llm-args', json.dumps(config.policy_model_args)])
        if config.user_simulator_model_args:
            command.extend(['--user-llm-args', json.dumps(config.user_simulator_model_args)])
        if config.max_concurrency is not None:
            command.extend(['--max-concurrency', str(config.max_concurrency)])
        if config.timeout_seconds is not None:
            command.extend(['--timeout', str(config.timeout_seconds)])
        env = os.environ.copy()
        for key in ('HTTPS_PROXY', 'HTTP_PROXY', 'ALL_PROXY', 'https_proxy', 'http_proxy', 'all_proxy'):
            env.pop(key, None)
        for model_args in (config.policy_model_args, config.user_simulator_model_args):
            if not isinstance(model_args, dict):
                continue
            api_key = model_args.get('api_key')
            if api_key and not env.get('OPENAI_API_KEY'):
                env['OPENAI_API_KEY'] = str(api_key)
            base_url = model_args.get('base_url')
            if base_url and not env.get('OPENAI_BASE_URL'):
                env['OPENAI_BASE_URL'] = str(base_url)
        subprocess.run(
            command,
            cwd=self.repo_dir,
            check=True,
            env=env,
        )
        results_path = self._results_path(save_to)
        if not results_path.exists():
            raise FileNotFoundError(f'tau2 finished but results.json was not found at {results_path}')
        payload = load_json(results_path)
        rows = _coerce_simulation_rows(payload)
        for row in rows:
            row.setdefault('benchmark', config.benchmark_name)
            row.setdefault('domain', config.domain)
            row.setdefault('task_split', config.task_split)
            row.setdefault('policy_model', config.policy_model)
            row.setdefault('user_simulator_model', config.user_simulator_model)
            row.setdefault('success', _trajectory_success(row))
            row.setdefault('num_steps', _trajectory_step_count(row))
            row.setdefault('num_tool_calls', _trajectory_tool_call_count(row))
        return rows


class MissingTau2Adapter:
    def run_tasks(self, config: Tau2RunConfig) -> list[dict[str, Any]]:
        raise NotImplementedError(
            'tau2 adapter not connected yet. Pass Tau2LocalCliAdapter(repo_dir=...) from the script '
            'after cloning and installing the official tau2 benchmark.'
        )
