#!/usr/bin/env python3
"""Matched checkpoint-repair experiments on AppWorld failures.

The repair unit in this script is an AppWorld environment interaction (a Python
code block), not an individual API call. A candidate is certified only by the
official state-based AppWorld evaluator. This script intentionally calls the
method "localized checkpoint repair", not strict MRS extraction.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from appworld import AppWorld
from openai import OpenAI


warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
BASE_OUTPUT = (
    ROOT / "experiments" / "outputs" / "simplified_full_code_agent" / "mrs"
)
REPAIR_OUTPUT = ROOT / "mrs_experiments" / "outputs"
API_BASE = os.environ.get("MRS_API_BASE", "https://api.openai.com/v1")
MODELS = ("deepseek-v3", "qwen3-max")
DATASETS = ("dev", "test_normal")


@dataclass
class Interaction:
    index: int
    code: str
    output: str


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temporary_path.replace(path)


def parse_interactions(path: Path) -> list[Interaction]:
    text = path.read_text()
    pattern = re.compile(
        r"^### Environment Interaction (\d+)\n-+\n"
        r"```python\n(.*?)\n```\n\n"
        r"```\n(.*?)\n```",
        re.MULTILINE | re.DOTALL,
    )
    interactions = [
        Interaction(index=int(match.group(1)), code=match.group(2), output=match.group(3))
        for match in pattern.finditer(text)
    ]
    if not interactions:
        raise RuntimeError(f"No interactions parsed from {path}")
    return interactions


def load_repair_prompt_messages(task_dir: Path) -> list[dict[str, str]]:
    records = [
        json.loads(line)
        for line in (task_dir / "logs" / "lm_calls.jsonl").read_text().splitlines()
        if line.strip()
    ]
    for record in records:
        output = record.get("output", {})
        choices = output.get("choices", [])
        if not choices:
            continue
        content = choices[0].get("message", {}).get("content") or ""
        if "```python" not in content:
            continue
        messages = []
        for message in record["input"]["messages"]:
            role = message.get("role")
            content_ = message.get("content")
            if role in {"system", "user", "assistant"} and isinstance(content_, str):
                messages.append({"role": role, "content": content_})
        return messages
    raise RuntimeError(f"No full-code LM call found in {task_dir}")


def failure_requirements(evaluation: dict[str, Any]) -> list[str]:
    requirements = []
    for failure in evaluation.get("failures", []):
        requirement = " ".join(str(failure.get("requirement", "")).split())
        if requirement:
            requirements.append(requirement)
    return requirements


def code_from_response(text: str) -> str:
    fenced = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return fenced.group(1).strip() if fenced else text.strip()


def call_model(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    seed: int,
    max_tokens: int = 6000,
    attempts: int = 6,
) -> tuple[str, dict[str, int], float]:
    started_at = time.time()
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                seed=seed,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content or ""
            usage = response.usage
            return (
                content,
                {
                    "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                    "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                },
                time.time() - started_at,
            )
        except Exception as exception:  # API errors vary across compatible providers.
            last_error = exception
            if attempt + 1 < attempts:
                time.sleep(min(2**attempt, 15))
    raise RuntimeError(f"Model call failed after {attempts} attempts: {last_error}")


def compact_interaction(interaction: Interaction, limit: int = 2400) -> str:
    code = interaction.code
    output = interaction.output
    if len(code) > limit:
        code = code[:limit] + "\n... [truncated]"
    if len(output) > 800:
        output = output[:800] + "\n... [truncated]"
    return (
        f"Interaction {interaction.index} code:\n```python\n{code}\n```\n"
        f"Observed output:\n```\n{output}\n```"
    )


def choose_doctor_anchor(
    client: OpenAI,
    model: str,
    instruction: str,
    interactions: list[Interaction],
    requirements: list[str],
) -> tuple[int, dict[str, Any]]:
    if len(interactions) == 1:
        return 0, {
            "raw": '{"anchor": 0, "reason": "only one interaction"}',
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "seconds": 0.0,
        }
    summaries = "\n\n".join(compact_interaction(item) for item in interactions)
    prompt = f"""You are the doctor in a checkpoint-repair system.

Task instruction:
{instruction}

The failed trajectory has {len(interactions)} environment interactions. An anchor
is the number of original interactions to keep. Choose an integer anchor from
0 through {len(interactions) - 1}; at least the final interaction must be replaced.
Choose the latest checkpoint that still permits correcting all verifier failures.

Verifier failure requirements (values and ground-truth solutions are withheld):
{json.dumps(requirements, ensure_ascii=False, indent=2)}

Trajectory:
{summaries}

Return only JSON:
{{"anchor": INTEGER, "reason": "brief reason"}}
"""
    raw, usage, seconds = call_model(
        client,
        model,
        [{"role": "system", "content": "Localize the earliest causal error in agent trajectories."},
         {"role": "user", "content": prompt}],
        temperature=0.0,
        seed=701,
        max_tokens=300,
    )
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        parsed = json.loads(match.group(0) if match else raw)
        anchor = int(parsed["anchor"])
    except Exception:
        anchor = 0
        parsed = {"anchor": 0, "reason": "unparseable doctor output; conservative fallback"}
    anchor = max(0, min(anchor, len(interactions) - 1))
    return anchor, {"raw": raw, "parsed": parsed, "usage": usage, "seconds": seconds}


def build_candidate_messages(
    base_messages: list[dict[str, str]],
    instruction: str,
    interactions: list[Interaction],
    requirements: list[str],
    anchor: int,
    method: str,
    candidate_index: int,
    previous_candidate_failures: list[list[str]],
) -> list[dict[str, str]]:
    trajectory = "\n\n".join(compact_interaction(item) for item in interactions)
    kept = "none (restart from the initial state)"
    if anchor:
        kept = f"interactions 1 through {anchor} have already been replayed"
    prior = ""
    if previous_candidate_failures:
        prior = (
            "\nEarlier candidates from the same checkpoint failed these requirements:\n"
            + json.dumps(previous_candidate_failures, ensure_ascii=False, indent=2)
        )
    repair_prompt = f"""The attempted solution below failed the official state-based verifier.
Produce one corrected Python code block to execute now.

Repair method: {method}
Candidate index: {candidate_index}
Task instruction: {instruction}
Checkpoint state: {kept}.
The replacement must finish the remaining task and call
apis.supervisor.complete_task exactly once. Do not undo correct prefix effects.
You may re-read state and authenticate again. Return only executable Python code.

Verifier failure requirements (ground-truth values and solution code withheld):
{json.dumps(requirements, ensure_ascii=False, indent=2)}
{prior}

Original failed trajectory:
{trajectory}
"""
    messages = [dict(message) for message in base_messages]
    messages.append(
        {
            "role": "assistant",
            "content": "```python\n" + interactions[-1].code + "\n```",
        }
    )
    messages.append({"role": "user", "content": repair_prompt})
    return messages


def count_api_calls(experiment_name: str, task_id: str) -> int:
    path = ROOT / "experiments" / "outputs" / experiment_name / "tasks" / task_id / "logs" / "api_calls.jsonl"
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text().splitlines() if line.strip())


def execute_and_evaluate(
    task_id: str,
    experiment_name: str,
    prefix: list[Interaction],
    candidate_code: str,
) -> dict[str, Any]:
    started_at = time.time()
    world = AppWorld(task_id=task_id, experiment_name=experiment_name)
    replay_outputs = []
    try:
        for interaction in prefix:
            replay_outputs.append(world.execute(interaction.code))
        candidate_output = world.execute(candidate_code)
        tracker = world.evaluate(suppress_errors=True)
        evaluation = tracker.to_dict(stats_only=False)
    finally:
        world.close()
    return {
        "success": not evaluation.get("failures"),
        "evaluation": evaluation,
        "replay_outputs": replay_outputs,
        "candidate_output": candidate_output,
        "api_calls_total": count_api_calls(experiment_name, task_id),
        "seconds": time.time() - started_at,
    }


def run_candidate(
    client: OpenAI,
    model: str,
    dataset: str,
    task_id: str,
    base_messages: list[dict[str, str]],
    instruction: str,
    interactions: list[Interaction],
    requirements: list[str],
    method: str,
    anchor: int,
    candidate_index: int,
    previous_candidate_failures: list[list[str]],
) -> dict[str, Any]:
    messages = build_candidate_messages(
        base_messages=base_messages,
        instruction=instruction,
        interactions=interactions,
        requirements=requirements,
        anchor=anchor,
        method=method,
        candidate_index=candidate_index,
        previous_candidate_failures=previous_candidate_failures,
    )
    temperature = 0.0 if method != "doctor_b3" else 0.25
    raw, usage, model_seconds = call_model(
        client,
        model,
        messages,
        temperature=temperature,
        seed=900 + candidate_index,
    )
    code = code_from_response(raw)
    safe_method = method.replace("_", "-")
    experiment_name = (
        f"mrs_repair/{dataset}/{model}/{safe_method}/candidate-{candidate_index}"
    )
    result = execute_and_evaluate(
        task_id=task_id,
        experiment_name=experiment_name,
        prefix=interactions[:anchor],
        candidate_code=code,
    )
    prefix_api_calls = 0
    for interaction in interactions[:anchor]:
        # This is a lower-cost, reproducible proxy based on baseline per-interaction
        # boundaries; total exact calls come from the repair run's API log.
        prefix_api_calls += interaction.code.count("apis.")
    result.update(
        {
            "method": method,
            "anchor": anchor,
            "kept_interactions": anchor,
            "regenerated_interactions": len(interactions) - anchor,
            "candidate_index": candidate_index,
            "raw_model_output": raw,
            "candidate_code": code,
            "usage": usage,
            "model_seconds": model_seconds,
            "prefix_api_call_syntax_count": prefix_api_calls,
        }
    )
    return result


def run_task(
    client: OpenAI,
    model: str,
    dataset: str,
    task_id: str,
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    baseline_task_dir = BASE_OUTPUT / model / dataset / "tasks" / task_id
    interactions = parse_interactions(baseline_task_dir / "logs" / "environment_io.md")
    base_messages = load_repair_prompt_messages(baseline_task_dir)
    requirements = failure_requirements(evaluation)
    world = AppWorld(
        task_id=task_id,
        experiment_name=f"mrs_repair_metadata/{dataset}/{model}",
    )
    try:
        instruction = world.task.instruction
    finally:
        world.close()

    doctor_anchor, doctor = choose_doctor_anchor(
        client, model, instruction, interactions, requirements
    )
    methods: dict[str, Any] = {}

    for method, anchor in [
        ("full_retry", 0),
        ("fixed_rollback_1", max(0, len(interactions) - 1)),
        ("fixed_rollback_3", max(0, len(interactions) - 3)),
    ]:
        methods[method] = run_candidate(
            client, model, dataset, task_id, base_messages, instruction, interactions,
            requirements, method, anchor, 1, [],
        )

    doctor_candidates = []
    prior_failures: list[list[str]] = []
    for candidate_index in range(1, 4):
        candidate = run_candidate(
            client, model, dataset, task_id, base_messages, instruction, interactions,
            requirements, "doctor_b3", doctor_anchor, candidate_index, prior_failures,
        )
        doctor_candidates.append(candidate)
        if not candidate["success"]:
            prior_failures.append(failure_requirements(candidate["evaluation"]))
    methods["doctor_b1"] = {
        **doctor_candidates[0],
        "method": "doctor_b1",
    }
    methods["doctor_b3"] = {
        "method": "doctor_b3",
        "anchor": doctor_anchor,
        "success": any(item["success"] for item in doctor_candidates),
        "attempts_used": next(
            (index + 1 for index, item in enumerate(doctor_candidates) if item["success"]),
            len(doctor_candidates),
        ),
        "candidates": doctor_candidates,
    }
    return {
        "model": model,
        "dataset": dataset,
        "task_id": task_id,
        "baseline_success": False,
        "baseline_num_interactions": len(interactions),
        "baseline_failure_requirements": requirements,
        "doctor": doctor,
        "methods": methods,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--dataset", choices=DATASETS, default="dev")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--task-id")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("MRS_SHARED_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set MRS_SHARED_API_KEY or OPENAI_API_KEY.")
    client = OpenAI(api_key=api_key, base_url=API_BASE, timeout=180.0, max_retries=2)
    baseline_evaluation_path = (
        BASE_OUTPUT / args.model / args.dataset / "evaluations" / f"{args.dataset}.json"
    )
    baseline_evaluation = read_json(baseline_evaluation_path)
    failed = [
        (task_id, evaluation)
        for task_id, evaluation in baseline_evaluation["individual"].items()
        if not evaluation["success"]
    ]
    if args.task_id:
        failed = [item for item in failed if item[0] == args.task_id]
        if not failed:
            raise RuntimeError(f"{args.task_id} is not a baseline failure for {args.model}.")
    else:
        failed = [
            item for index, item in enumerate(failed)
            if index % args.num_shards == args.shard_index
        ]
    print(
        f"model={args.model} dataset={args.dataset} "
        f"shard={args.shard_index}/{args.num_shards} "
        f"tasks={len(failed)}",
        flush=True,
    )
    for index, (task_id, evaluation) in enumerate(failed, start=1):
        output_root = REPAIR_OUTPUT / args.model
        if args.dataset != "dev":
            output_root = REPAIR_OUTPUT / args.dataset / args.model
        output_path = output_root / "tasks" / f"{task_id}.json"
        if output_path.exists() and not args.overwrite:
            print(f"[{index}/{len(failed)}] skip {task_id}", flush=True)
            continue
        print(f"[{index}/{len(failed)}] run {task_id}", flush=True)
        started_at = time.time()
        try:
            result = run_task(
                client, args.model, args.dataset, task_id, evaluation
            )
            result["task_seconds"] = time.time() - started_at
            result["runner_error"] = None
        except Exception as exception:
            result = {
                "model": args.model,
                "dataset": args.dataset,
                "task_id": task_id,
                "runner_error": repr(exception),
                "task_seconds": time.time() - started_at,
            }
        write_json_atomic(output_path, result)
        print(
            f"[{index}/{len(failed)}] done {task_id} "
            f"error={result.get('runner_error')} seconds={result['task_seconds']:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
