from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import traceback
from typing import Any
import uuid


for _proxy_key in (
    'HTTPS_PROXY',
    'HTTP_PROXY',
    'ALL_PROXY',
    'https_proxy',
    'http_proxy',
    'all_proxy',
):
    os.environ.pop(_proxy_key, None)


def ensure_tau2_imports(repo_dir: str | Path) -> None:
    src_dir = Path(repo_dir).expanduser().resolve() / 'src'
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage  # type: ignore  # noqa: E402
from tau2.data_model.message import AssistantMessage, Message, MultiToolMessage, ToolCall, ToolMessage, UserMessage  # type: ignore  # noqa: E402
from tau2.data_model.simulation import Results, SimulationRun, TextRunConfig  # type: ignore  # noqa: E402
from tau2.data_model.tasks import InitialState, Task  # type: ignore  # noqa: E402
from tau2.orchestrator.orchestrator import Orchestrator  # type: ignore  # noqa: E402
from tau2.runner.build import _build_env_kwargs, build_agent, build_environment, build_user  # type: ignore  # noqa: E402
from tau2.runner.simulation import run_simulation  # type: ignore  # noqa: E402
from tau2.user.user_simulator_base import HalfDuplexUser, STOP, UserState, ValidUserInputMessage  # type: ignore  # noqa: E402
from tau2.utils.utils import get_now  # type: ignore  # noqa: E402

from VRSO.formal_experiments.runtime.search.repair_generator import RepairCandidate, RepairPlan


@dataclass
class Tau2RepairAttemptResult:
    recovered: bool
    reward: float
    termination_reason: str
    simulation: SimulationRun | None
    error_message: str | None = None


class RepairAgentState:
    def __init__(
        self,
        *,
        base_state: Any | None,
        message_history: list[Message] | None = None,
        next_repair_index: int = 0,
        next_suffix_index: int = 0,
    ) -> None:
        self.base_state = base_state
        self.message_history = list(message_history or [])
        self.next_repair_index = next_repair_index
        self.next_suffix_index = next_suffix_index


class ScriptedUserState(UserState):
    next_message_index: int = 0


class PreplannedRepairAgent(HalfDuplexAgent[RepairAgentState]):
    def __init__(
        self,
        *,
        base_agent: Any | None,
        repair_messages: list[AssistantMessage],
        suffix_messages: list[AssistantMessage] | None = None,
    ) -> None:
        tools = base_agent.tools if base_agent is not None else []
        domain_policy = base_agent.domain_policy if base_agent is not None else None
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.base_agent = base_agent
        self.repair_messages = repair_messages
        self.suffix_messages = suffix_messages or []

    def set_seed(self, seed: int) -> None:
        if self.base_agent is not None:
            self.base_agent.set_seed(seed)

    def is_stop(self, message: AssistantMessage) -> bool:
        if self.base_agent is not None:
            return self.base_agent.is_stop(message)
        return bool(message.content and STOP in message.content)

    def get_init_state(self, message_history: list[Message] | None = None) -> RepairAgentState:
        return RepairAgentState(
            base_state=(
                self.base_agent.get_init_state(message_history=message_history)
                if self.base_agent is not None
                else None
            ),
            message_history=message_history,
        )

    def stop(
        self,
        message: ValidAgentInputMessage | None = None,
        state: RepairAgentState | None = None,
    ) -> None:
        if self.base_agent is not None:
            self.base_agent.stop(message, None if state is None else state.base_state)

    def _append_incoming_message(self, message: ValidAgentInputMessage, state: RepairAgentState) -> None:
        target_messages = (
            state.base_state.messages
            if state.base_state is not None and hasattr(state.base_state, 'messages')
            else state.message_history
        )
        if isinstance(message, MultiToolMessage):
            target_messages.extend(message.tool_messages)
            return
        target_messages.append(message)

    def generate_next_message(
        self,
        message: ValidAgentInputMessage,
        state: RepairAgentState,
    ) -> tuple[AssistantMessage, RepairAgentState]:
        if state.next_repair_index >= len(self.repair_messages):
            if state.next_suffix_index < len(self.suffix_messages):
                self._append_incoming_message(message, state)
                scripted = self.suffix_messages[state.next_suffix_index].model_copy(deep=True)
                scripted.timestamp = get_now()
                scripted.turn_idx = None
                target_messages = (
                    state.base_state.messages
                    if state.base_state is not None and hasattr(state.base_state, 'messages')
                    else state.message_history
                )
                target_messages.append(scripted)
                state.next_suffix_index += 1
                return scripted, state
            if self.base_agent is not None:
                assistant_message, base_state = self.base_agent.generate_next_message(
                    message, state.base_state
                )
                state.base_state = base_state
                return assistant_message, state
            stop_message = AssistantMessage(role='assistant', content=STOP)
            return stop_message, state

        self._append_incoming_message(message, state)
        planned = self.repair_messages[state.next_repair_index].model_copy(deep=True)
        planned.timestamp = get_now()
        planned.turn_idx = None
        target_messages = (
            state.base_state.messages
            if state.base_state is not None and hasattr(state.base_state, 'messages')
            else state.message_history
        )
        target_messages.append(planned)
        state.next_repair_index += 1
        return planned, state


class ScriptedReplayUser(HalfDuplexUser[ScriptedUserState]):
    """Replay original user turns after the repaired branch rejoins the suffix.

    This avoids introducing a second LLM user simulator into repair evaluation and
    better matches the branch-consistent replay objective: reuse the original user
    continuation whenever possible, while still allowing the environment to execute
    user tool calls from the original trajectory.
    """

    def __init__(self, *, scripted_messages: list[UserMessage]) -> None:
        super().__init__(instructions=None, tools=None)
        self.scripted_messages = scripted_messages

    def set_seed(self, seed: int) -> None:
        return None

    @classmethod
    def is_stop(cls, message: UserMessage) -> bool:
        return bool(message.content and STOP in message.content)

    def get_init_state(self, message_history: list[Message] | None = None) -> ScriptedUserState:
        return ScriptedUserState(
            system_messages=[],
            messages=list(message_history or []),
            next_message_index=0,
        )

    def _append_incoming_message(
        self,
        message: ValidUserInputMessage,
        state: ScriptedUserState,
    ) -> None:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
            return
        state.messages.append(message)

    def generate_next_message(
        self,
        message: ValidUserInputMessage,
        state: ScriptedUserState,
    ) -> tuple[UserMessage, ScriptedUserState]:
        self._append_incoming_message(message, state)
        if state.next_message_index >= len(self.scripted_messages):
            next_message = UserMessage(role='user', content=STOP)
        else:
            next_message = self.scripted_messages[state.next_message_index].model_copy(deep=True)
            next_message.timestamp = get_now()
            next_message.turn_idx = None
            state.next_message_index += 1
        state.messages.append(next_message)
        return next_message, state


def load_results(results_path: str | Path) -> Results:
    return Results.load(Path(results_path))


def build_text_run_config(
    *,
    results: Results,
    domain: str,
    timeout_seconds: int | None = None,
) -> TextRunConfig:
    info = results.info
    return TextRunConfig(
        domain=domain,
        task_set_name=domain,
        agent='llm_agent',
        llm_agent=info.agent_info.llm or 'openai/glm-5',
        llm_args_agent=deepcopy(info.agent_info.llm_args or {}),
        user='user_simulator',
        llm_user=info.user_info.llm or 'openai/glm-5',
        llm_args_user=deepcopy(info.user_info.llm_args or {}),
        max_steps=info.max_steps,
        max_errors=info.max_errors,
        seed=info.seed,
        timeout=timeout_seconds,
    )


def get_failed_simulations_by_task_id(results: Results) -> dict[str, SimulationRun]:
    failed: dict[str, SimulationRun] = {}
    for simulation in results.simulations:
        reward = simulation.reward_info.reward if simulation.reward_info else 0.0
        if reward >= 1.0:
            continue
        failed[str(simulation.task_id)] = simulation
    return failed


def get_tasks_by_id(results: Results) -> dict[str, Task]:
    return {str(task.id): task for task in results.tasks}


def step_turn_idx(trajectory: dict[str, Any], step_id: int) -> int:
    steps = trajectory.get('steps', [])
    step = steps[step_id]
    assistant_action = step.get('assistant_action') or {}
    turn_idx = assistant_action.get('turn_idx')
    if turn_idx is None:
        raise ValueError(f'missing turn_idx for step_id={step_id}')
    return int(turn_idx)


def step_end_turn_idx(trajectory: dict[str, Any], step_id: int) -> int:
    steps = trajectory.get('steps', [])
    step = steps[step_id]
    assistant_action = step.get('assistant_action') or {}
    turn_idx = assistant_action.get('turn_idx')
    if turn_idx is None:
        raise ValueError(f'missing turn_idx for step_id={step_id}')
    tool_call_id = assistant_action.get('tool_call_id')
    if not tool_call_id:
        return int(turn_idx)
    for observation in trajectory.get('tool_observations', []):
        if observation.get('tool_call_id') != tool_call_id:
            continue
        obs_turn_idx = observation.get('turn_idx')
        if obs_turn_idx is not None:
            return int(obs_turn_idx)
    return int(turn_idx)


def build_prefix_messages(simulation: SimulationRun, *, start_turn_idx: int) -> list[Message]:
    return [message.model_copy(deep=True) for message in simulation.get_messages()[:start_turn_idx]]


def build_failed_suffix_messages(
    simulation: SimulationRun,
    *,
    start_turn_idx: int,
    limit: int = 10,
) -> list[dict[str, Any]]:
    suffix = simulation.get_messages()[start_turn_idx : start_turn_idx + limit]
    return [message.model_dump(mode='json') for message in suffix]


def build_scripted_user_messages(
    simulation: SimulationRun,
    *,
    start_turn_idx: int,
) -> list[UserMessage]:
    scripted: list[UserMessage] = []
    for message in simulation.get_messages()[start_turn_idx:]:
        if isinstance(message, UserMessage):
            scripted.append(message.model_copy(deep=True))
    return scripted


def build_scripted_assistant_messages(
    simulation: SimulationRun,
    *,
    start_turn_idx: int,
) -> list[AssistantMessage]:
    scripted: list[AssistantMessage] = []
    for message in simulation.get_messages()[start_turn_idx:]:
        if isinstance(message, AssistantMessage):
            scripted.append(message.model_copy(deep=True))
    return scripted


def make_repair_task(task: Task, *, prefix_messages: list[Message]) -> Task:
    task_copy = task.model_copy(deep=True)
    initial_state = task_copy.initial_state.model_copy(deep=True) if task_copy.initial_state else InitialState()
    initial_state.message_history = [message.model_copy(deep=True) for message in prefix_messages]
    task_copy.initial_state = initial_state
    return task_copy


def available_tool_schemas(config: TextRunConfig, task: Task) -> list[dict[str, Any]]:
    env_kwargs = _build_env_kwargs(config, task)
    environment = build_environment(config.domain, solo_mode=False, env_kwargs=env_kwargs)
    tools = []
    for tool in environment.get_tools():
        tools.append(
            {
                'name': tool.name,
                'description': tool.short_desc,
                'params': getattr(tool, 'params', None).model_json_schema()
                if getattr(tool, 'params', None) is not None
                else None,
            }
        )
    return tools


def task_summary(task: Task) -> dict[str, Any]:
    evaluation_criteria = task.evaluation_criteria
    return {
        'user_scenario': str(task.user_scenario),
        'required_actions': [
            {
                'requestor': action.requestor,
                'name': action.name,
                'arguments': action.arguments,
            }
            for action in (evaluation_criteria.actions or [])
        ]
        if evaluation_criteria is not None
        else [],
        'env_assertions': [
            assertion.model_dump(mode='json')
            for assertion in (evaluation_criteria.env_assertions or [])
        ]
        if evaluation_criteria is not None
        else [],
    }


def candidate_to_assistant_message(candidate: RepairCandidate) -> AssistantMessage:
    if candidate.action_type == 'tool_call':
        if not candidate.tool_name:
            raise ValueError('tool_call candidate missing tool_name')
        return AssistantMessage(
            role='assistant',
            content=None,
            tool_calls=[
                ToolCall(
                    id=f'tool-{uuid.uuid4().hex}',
                    name=candidate.tool_name,
                    arguments=candidate.tool_args or {},
                    requestor='assistant',
                )
            ],
        )
    if not candidate.message:
        raise ValueError('message candidate missing message content')
    return AssistantMessage(role='assistant', content=candidate.message)


def run_repair_attempt(
    *,
    config: TextRunConfig,
    task: Task,
    seed: int | None,
    repair_plan: RepairPlan,
    scripted_user_messages: list[UserMessage] | None = None,
    scripted_assistant_suffix: list[AssistantMessage] | None = None,
    timeout_seconds: int | None = None,
) -> Tau2RepairAttemptResult:
    env_kwargs = _build_env_kwargs(config, task)
    environment = build_environment(config.domain, solo_mode=False, env_kwargs=env_kwargs)
    base_agent = None
    if scripted_assistant_suffix is None:
        base_agent = build_agent(
            'llm_agent',
            environment,
            llm=config.llm_agent,
            llm_args=deepcopy(config.llm_args_agent),
            task=task,
            solo_mode=False,
        )
    if scripted_user_messages is not None:
        user = ScriptedReplayUser(scripted_messages=scripted_user_messages)
    else:
        user = build_user(
            'user_simulator',
            environment,
            task,
            llm=config.llm_user,
            llm_args=deepcopy(config.llm_args_user),
            persona_config=None,
            solo_mode=False,
        )
    try:
        repair_messages = [candidate_to_assistant_message(step) for step in repair_plan.steps]
        repair_agent = PreplannedRepairAgent(
            base_agent=base_agent,
            repair_messages=repair_messages,
            suffix_messages=scripted_assistant_suffix,
        )
        orchestrator = Orchestrator(
            domain=config.domain,
            agent=repair_agent,
            user=user,
            environment=environment,
            task=task,
            max_steps=config.max_steps,
            max_errors=config.max_errors,
            seed=seed,
            simulation_id=str(uuid.uuid4()),
            timeout=timeout_seconds if timeout_seconds is not None else config.timeout,
        )
        simulation = run_simulation(orchestrator, env_kwargs=env_kwargs)
        reward = simulation.reward_info.reward if simulation.reward_info else 0.0
        return Tau2RepairAttemptResult(
            recovered=reward >= 1.0,
            reward=reward,
            termination_reason=str(simulation.termination_reason),
            simulation=simulation,
        )
    except Exception as exc:
        # Invalid LLM-generated tool names/args should count as failed repair attempts,
        # not crash the whole search job.
        print(
            f'[tau2_repair_execution_error] {type(exc).__name__}: {exc}\n'
            f'{traceback.format_exc()}',
            file=sys.stderr,
            flush=True,
        )
        return Tau2RepairAttemptResult(
            recovered=False,
            reward=0.0,
            termination_reason='repair_execution_error',
            simulation=None,
            error_message=f'{type(exc).__name__}: {exc}',
        )
