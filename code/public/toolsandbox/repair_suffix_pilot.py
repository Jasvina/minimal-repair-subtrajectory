"""Checkpointed suffix-repair pilot on failed ToolSandbox trajectories."""

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any, Iterable, Union, cast

import polars as pl
from openai import NotGiven
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam, ChatCompletionToolParam

from tool_sandbox.common.execution_context import (
    DatabaseNamespace,
    ExecutionContext,
    RoleType,
    set_current_context,
)
from tool_sandbox.common.message_conversion import serialize_to_conversation
from tool_sandbox.common.message_conversion import Message
from tool_sandbox.common.tool_discovery import ToolBackend
from tool_sandbox.roles.execution_environment import (
    ExecutionEnvironment,
    respond_to_single_message,
)
from tool_sandbox.roles.openai_api_agent import DeepSeekV3Agent
from tool_sandbox.roles.openai_api_user import DeepSeekV3User
from tool_sandbox.scenarios import named_scenarios

from analyze_functional_success import is_functional_success


class RepairAgent(DeepSeekV3Agent):
    def __init__(self, instruction: str) -> None:
        super().__init__()
        self.instruction = instruction

    def model_inference(
        self,
        openai_messages: list[dict[str, Any]],
        openai_tools: Union[Iterable[ChatCompletionToolParam], NotGiven],
    ) -> ChatCompletion:
        messages = [
            {"role": "system", "content": self.instruction},
            *openai_messages,
        ]
        response = self.openai_client.chat.completions.create(
            model=self.model_name,
            messages=cast(list[ChatCompletionMessageParam], messages),
            tools=openai_tools,
        )
        tool_calls = response.choices[0].message.tool_calls
        if tool_calls and len(tool_calls) > 1:
            response.choices[0].message.tool_calls = tool_calls[:1]
        return response


def truncate_context(serialized: dict[str, Any], anchor: int) -> ExecutionContext:
    context = ExecutionContext.from_dict(serialized)
    for namespace in DatabaseNamespace:
        context._dbs[namespace] = context._dbs[namespace].filter(
            pl.col("sandbox_message_index") <= anchor
        )
    return context


def initialize_console(context: ExecutionContext) -> None:
    set_current_context(context)
    sandbox = context.get_database(
        DatabaseNamespace.SANDBOX,
        get_all_history_snapshots=True,
        drop_sandbox_message_index=False,
    )
    for row in sandbox.iter_rows(named=True):
        if row["sender"] == RoleType.SYSTEM and row["recipient"] == RoleType.EXECUTION_ENVIRONMENT:
            message_data = {
                key: value
                for key, value in row.items()
                if key != "sandbox_message_index"
            }
            respond_to_single_message(
                context.interactive_console,
                Message(**message_data),
                RoleType.EXECUTION_ENVIRONMENT,
            )


def continue_rollout(
    context: ExecutionContext,
    scenario: Any,
    instruction: str,
) -> ExecutionContext:
    initialize_console(context)
    roles = {
        RoleType.AGENT: RepairAgent(instruction),
        RoleType.USER: DeepSeekV3User(),
        RoleType.EXECUTION_ENVIRONMENT: ExecutionEnvironment(),
    }
    initial_system_messages = scenario.starting_context.max_sandbox_message_index
    for _ in range(scenario.max_messages + 1):
        sandbox = context.get_database(
            DatabaseNamespace.SANDBOX, drop_sandbox_message_index=False
        )
        if not sandbox["conversation_active"][-1]:
            break
        if sandbox["sandbox_message_index"][-1] >= scenario.max_messages + initial_system_messages:
            break
        recipient = sandbox["recipient"][-1]
        roles[recipient].respond()
        context = __import__(
            "tool_sandbox.common.execution_context", fromlist=["get_current_context"]
        ).get_current_context()
    return context


def decision_anchors(serialized: dict[str, Any]) -> list[int]:
    rows = serialized["_dbs"]["SANDBOX"]
    return [
        row["sandbox_message_index"]
        for row in rows
        if row["recipient"] == str(RoleType.AGENT)
        and row["sender"] in {str(RoleType.USER), str(RoleType.EXECUTION_ENVIRONMENT)}
    ]


def doctor_select_anchor(
    serialized: dict[str, Any],
    anchors: list[int],
    compact_log: str,
) -> tuple[int, str]:
    rows = serialized["_dbs"]["SANDBOX"]
    row_by_index = {
        row["sandbox_message_index"]: row
        for row in rows
        if row["sandbox_message_index"] in anchors
    }
    choices = [
        {
            "anchor": anchor,
            "incoming_sender": row_by_index[anchor]["sender"],
            "incoming_content": row_by_index[anchor]["content"],
        }
        for anchor in anchors
    ]
    prompt = (
        "Act as a trajectory repair doctor. The tool-agent attempt below failed. "
        "Choose the LATEST listed checkpoint that is still early enough to undo or "
        "avoid the causal failure and complete the task. Do not choose a checkpoint "
        "after an irreversible wrong state change. Return only JSON with integer field "
        "`anchor` and short string field `reason`.\nCHECKPOINTS:\n"
        + json.dumps(choices, ensure_ascii=False)
        + "\nFAILED ATTEMPT:\n"
        + compact_log
    )
    client = DeepSeekV3Agent()
    response = client.openai_client.chat.completions.create(
        model=client.model_name,
        messages=[{"role": "user", "content": prompt}],
    )
    content = response.choices[0].message.content or ""
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if not match:
        return anchors[0], "doctor output was not JSON; used earliest checkpoint"
    parsed = json.loads(match.group(0))
    anchor = int(parsed["anchor"])
    if anchor not in anchors:
        return anchors[0], "doctor chose an invalid checkpoint; used earliest checkpoint"
    return anchor, str(parsed.get("reason", ""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-failures", type=int, default=5)
    parser.add_argument("--anchors-per-failure", type=int, default=3)
    parser.add_argument(
        "--anchor-strategy",
        choices=("latest", "first", "doctor", "fixed"),
        default="latest",
    )
    parser.add_argument("--rollback-decisions", type=int, default=1)
    args = parser.parse_args()

    summary_path = args.summary or (args.baseline_dir / "result_summary.json")
    summary = json.loads(summary_path.read_text())
    scenarios = named_scenarios(preferred_tool_backend=ToolBackend.DEFAULT)
    failures = [
        row
        for row in summary["per_scenario_results"]
        if not is_functional_success(row, scenarios[row["name"]])
    ][: args.max_failures]
    args.output.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    jsonl_path = args.output / "suffix_repair_results.jsonl"
    # Resume support: keep rows only for failures that finished all candidates;
    # partially processed failures are purged and rerun from scratch.
    completed_names: set = set()
    if jsonl_path.exists():
        existing_rows = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        completed_names = {
            row["name"] for row in existing_rows if row.get("failure_completed")
        }
        results.extend(
            row
            for row in existing_rows
            if row["name"] in completed_names and not row.get("failure_completed")
        )
        with jsonl_path.open("w", encoding="utf-8") as stream:
            for row in existing_rows:
                if row["name"] in completed_names:
                    stream.write(json.dumps(row) + "\n")
    for failure in failures:
        name = failure["name"]
        if name in completed_names:
            continue
        trajectory_dir = args.baseline_dir / "trajectories" / name
        serialized = json.loads(
            (trajectory_dir / "execution_context.json").read_text(encoding="utf-8")
        )
        failed_conversation = json.loads(
            (trajectory_dir / "conversation.json").read_text(encoding="utf-8")
        )
        compact_messages = []
        for message in failed_conversation:
            compact_message = {
                key: message[key]
                for key in ("role", "content", "name", "tool_calls")
                if key in message
            }
            compact_messages.append(compact_message)
        compact_log = json.dumps(compact_messages, ensure_ascii=False)
        instruction = (
            "You are repairing a failed tool-using agent trajectory. Continue from the "
            "provided checkpoint. The prior complete attempt is shown below and received "
            f"official verifier score {failure['similarity']}. Identify the causal error, "
            "avoid repeating it, satisfy the user's request, avoid unintended state changes, "
            "and finish the conversation. Prior failed attempt:\n" + compact_log
        )
        scenario_start = scenarios[name].starting_context.max_sandbox_message_index
        all_anchors = [
            anchor
            for anchor in decision_anchors(serialized)
            if anchor >= scenario_start
        ]
        doctor_reason = None
        if args.anchor_strategy == "doctor":
            doctor_anchor, doctor_reason = doctor_select_anchor(
                serialized, all_anchors, compact_log
            )
            doctor_index = all_anchors.index(doctor_anchor)
            anchors = all_anchors[
                max(0, doctor_index - args.anchors_per_failure + 1) : doctor_index + 1
            ]
        elif args.anchor_strategy == "first":
            anchors = all_anchors[: args.anchors_per_failure]
        elif args.anchor_strategy == "fixed":
            rollback = min(args.rollback_decisions, len(all_anchors))
            anchors = [all_anchors[-rollback]]
        else:
            anchors = all_anchors[-args.anchors_per_failure :]
        for anchor in reversed(anchors):
            context = truncate_context(copy.deepcopy(serialized), anchor)
            repaired = continue_rollout(context, scenarios[name], instruction)
            evaluation = scenarios[name].evaluation.evaluate(
                execution_context=repaired,
                max_turn_count=scenarios[name].max_messages,
            )
            row = {
                "name": name,
                "anchor": anchor,
                "baseline_similarity": failure["similarity"],
                "similarity": evaluation.similarity,
                "milestone_similarity": evaluation.milestone_similarity,
                "minefield_similarity": evaluation.minefield_similarity,
                "milestone_mapping": evaluation.milestone_mapping,
                "minefield_mapping": evaluation.minefield_mapping,
                "success": evaluation.similarity == 1,
                "doctor_reason": doctor_reason,
            }
            row["functional_success"] = is_functional_success(
                row, scenarios[name]
            )
            results.append(row)
            candidate_dir = args.output / "trajectories" / name / f"anchor_{anchor}"
            candidate_dir.mkdir(parents=True, exist_ok=True)
            conversation = serialize_to_conversation(
                execution_context=repaired,
                evaluation_result=evaluation,
                milestones=scenarios[name].evaluation.milestone_matcher.milestones,
                minefields=scenarios[name].evaluation.minefield_matcher.milestones,
            )
            (candidate_dir / "conversation.json").write_text(
                json.dumps(conversation, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(row), flush=True)
            with jsonl_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            if row["functional_success"]:
                break
        with jsonl_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"name": name, "failure_completed": True}) + "\n")
    (args.output / "suffix_repair_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
