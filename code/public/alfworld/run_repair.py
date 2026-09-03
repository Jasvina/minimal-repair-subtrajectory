#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import yaml
from alfworld.agents.environment import get_environment
from openai import OpenAI

from run_llm_baseline import DEFAULT_BASE_URL, parse_action, compact_text, call_model

REPAIR_SYSTEM = """You are repairing a failed ALFWorld text-game trajectory.
You must complete the household task by choosing exactly one action from the admissible command list at each step.
Return only JSON in this exact schema: {"action": "one admissible command"}.
Do not invent actions. Do not include explanations."""

ANCHOR_SYSTEM = """You are selecting a checkpoint for localized repair of a failed ALFWorld trajectory.
Return only JSON in this exact schema: {"anchor": integer}.
The anchor is the number of initial actions to keep before regenerating the suffix. Use 0 for full retry."""


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def make_env_at_episode(config: dict[str, Any], split: str, episode_index: int):
    env = get_environment(config["env"]["type"])(config, train_eval=split).init_env(batch_size=1)
    obs = info = None
    for _ in range(episode_index + 1):
        obs, info = env.reset()
    return env, obs, info


def trajectory_text(steps: list[dict[str, Any]], limit: int = 4500) -> str:
    lines = []
    for step in steps:
        lines.append(f"{step['step_index']}. obs={compact_text(step['observation'], 500)} action={step['action']}")
    return compact_text("\n".join(lines), limit)


def choose_anchor(client: OpenAI, model: str, record: dict[str, Any], seed: int) -> int:
    steps = record["steps"]
    max_anchor = max(0, len(steps) - 1)
    prompt = f"""The following ALFWorld attempt failed.
Initial task observation:
{compact_text(steps[0]['observation'] if steps else '', 1200)}

Failed trajectory:
{trajectory_text(steps)}

Choose a localized checkpoint anchor between 0 and {max_anchor}. Prefer keeping a correct prefix but regenerating from the likely first bad action. Return JSON only."""
    raw, _, _, error = call_model(
        client,
        model,
        [{"role": "system", "content": ANCHOR_SYSTEM}, {"role": "user", "content": prompt}],
        seed=seed,
        attempts=4,
    )
    if error:
        return max(0, len(steps) - 3)
    try:
        value = int(json.loads(raw).get("anchor", 0))
    except Exception:
        match = re.search(r"\d+", raw)
        value = int(match.group(0)) if match else max(0, len(steps) - 3)
    return max(0, min(max_anchor, value))


def build_repair_messages(
    record: dict[str, Any],
    method: str,
    anchor: int,
    current_observation: str,
    current_history: list[dict[str, str]],
    admissible: list[str],
    candidate_index: int,
) -> list[dict[str, str]]:
    steps = record["steps"]
    failed_text = trajectory_text(steps)
    kept = "\n".join(f"{i}. {steps[i]['action']}" for i in range(min(anchor, len(steps))))
    history_text = "\n".join(f"Observation: {item['observation']}\nAction: {item['action']}" for item in current_history[-8:])
    prompt = f"""Repair method: {method}, candidate {candidate_index}.
The previous attempt failed to complete the ALFWorld task.

Initial task observation:
{compact_text(steps[0]['observation'] if steps else '', 1200)}

Failed trajectory:
{failed_text}

Kept prefix actions before this checkpoint:
{compact_text(kept, 1000) if kept else '(none)'}

Current observation after replaying kept prefix:
{compact_text(current_observation)}

Current repair history:
{compact_text(history_text, 2000) if history_text else '(none)'}

Admissible commands:
{json.dumps(admissible, ensure_ascii=False)}

Choose the single best next action. Return only JSON."""
    return [{"role": "system", "content": REPAIR_SYSTEM}, {"role": "user", "content": prompt}]


def run_candidate(
    client: OpenAI,
    model: str,
    config: dict[str, Any],
    split: str,
    record: dict[str, Any],
    method: str,
    anchor: int,
    candidate_index: int,
    max_steps: int,
    seed: int,
    step_sleep: float,
) -> dict[str, Any]:
    prefix_actions = [step["action"] for step in record["steps"][:anchor]]
    # Episode cap must cover replayed prefix plus the fresh generation budget,
    # otherwise long-prefix rollbacks get zero generation budget unfairly.
    candidate_config = json.loads(json.dumps(config))
    episode_cap = len(prefix_actions) + max_steps + 2
    candidate_config["dagger"]["training"]["max_nb_steps_per_episode"] = episode_cap
    candidate_config["rl"]["training"]["max_nb_steps_per_episode"] = episode_cap
    env, obs, info = make_env_at_episode(candidate_config, split, record["episode_index"])
    replay = []
    usage_total = 0
    try:
        done = False
        won = False
        for action in prefix_actions:
            next_obs, scores, dones, infos = env.step([action])
            replay.append({"action": action, "observation_before": obs[0], "done": bool(dones[0]), "won": bool(infos.get("won", [False])[0])})
            obs, info = next_obs, infos
            if bool(dones[0]):
                done = True
                won = bool(infos.get("won", [False])[0])
                break
        generated = []
        history = []
        remaining = max_steps
        runner_error = None
        for step_index in range(remaining):
            if done:
                break
            admissible = list(info.get("admissible_commands", [[]])[0])
            if not admissible:
                runner_error = "no_admissible_commands"
                break
            messages = build_repair_messages(record, method, anchor, obs[0], history, admissible, candidate_index)
            raw, usage, seconds, error = call_model(client, model, messages, seed + step_index, attempts=6)
            usage_total += usage.get("total_tokens", 0)
            if error:
                runner_error = error
                break
            if step_sleep > 0:
                time.sleep(step_sleep)
            action = parse_action(raw, admissible)
            next_obs, scores, dones, infos = env.step([action])
            done = bool(dones[0])
            won = bool(infos.get("won", [False])[0])
            generated.append({
                "step_index": step_index,
                "observation": obs[0],
                "admissible_commands": admissible,
                "raw_model_output": raw,
                "action": action,
                "score": float(scores[0]),
                "done": done,
                "won": won,
                "usage": usage,
                "model_seconds": seconds,
            })
            history.append({"observation": obs[0], "action": action})
            obs, info = next_obs, infos
        return {
            "method": method,
            "anchor": anchor,
            "candidate_index": candidate_index,
            "success": won,
            "done": done,
            "runner_error": runner_error,
            "kept_actions": len(prefix_actions),
            "generated_actions": len(generated),
            "total_tokens": usage_total,
            "replayed_prefix": replay,
            "generated_steps": generated,
        }
    finally:
        env.close()


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    methods = ["full_retry", "fixed_rollback_1", "fixed_rollback_3", "doctor_b1", "doctor_b3"]
    summary: dict[str, Any] = {}
    for method in methods:
        items = [record["methods"][method] for record in records if method in record.get("methods", {})]
        completed = [item for item in items if item.get("runner_error") is None]
        successes = sum(1 for item in completed if item.get("success"))
        summary[method] = {
            "completed": len(completed),
            "successes": successes,
            "rate_completed": successes / len(completed) if completed else 0.0,
            "runner_errors": len(items) - len(completed),
            "mean_generated_actions": sum(item.get("generated_actions", 0) for item in completed) / len(completed) if completed else 0.0,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="qwen3-max")
    parser.add_argument("--split", default="eval_in_distribution")
    parser.add_argument("--max-failures", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--doctor-candidates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=700)
    parser.add_argument("--step-sleep", type=float, default=5.0)
    args = parser.parse_args()

    api_key = os.environ.get("MRS_SHARED_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set MRS_SHARED_API_KEY or OPENAI_API_KEY")
    client = OpenAI(api_key=api_key, base_url=os.environ.get("MRS_API_BASE", DEFAULT_BASE_URL), timeout=120.0, max_retries=2)
    config = load_config(args.config)
    baseline = read_json(args.baseline)
    config["dataset"]["num_eval_games"] = baseline["episodes_requested"]
    config["dagger"]["training"]["max_nb_steps_per_episode"] = args.max_steps
    config["rl"]["training"]["max_nb_steps_per_episode"] = args.max_steps

    failures = [record for record in baseline["records"] if record.get("runner_error") is None and not record.get("success")]
    failures = failures[: args.max_failures]
    outputs = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index, record in enumerate(failures, start=1):
        steps = record["steps"]
        anchors = {
            "full_retry": 0,
            "fixed_rollback_1": max(0, len(steps) - 1),
            "fixed_rollback_3": max(0, len(steps) - 3),
        }
        doctor_anchor = choose_anchor(client, args.model, record, args.seed + index * 100)
        methods: dict[str, Any] = {}
        for method in ["full_retry", "fixed_rollback_1", "fixed_rollback_3"]:
            methods[method] = run_candidate(client, args.model, config, args.split, record, method, anchors[method], 1, args.max_steps, args.seed + index * 1000, args.step_sleep)
        doctor_candidates = []
        for candidate_index in range(1, args.doctor_candidates + 1):
            candidate = run_candidate(client, args.model, config, args.split, record, "doctor_b3", doctor_anchor, candidate_index, args.max_steps, args.seed + index * 1000 + candidate_index * 100, args.step_sleep)
            doctor_candidates.append(candidate)
            if candidate.get("success"):
                break
        methods["doctor_b1"] = {**doctor_candidates[0], "method": "doctor_b1"}
        methods["doctor_b3"] = {
            "method": "doctor_b3",
            "anchor": doctor_anchor,
            "success": any(item.get("success") for item in doctor_candidates),
            "runner_error": None if any(item.get("runner_error") is None for item in doctor_candidates) else doctor_candidates[-1].get("runner_error"),
            "kept_actions": doctor_anchor,
            "generated_actions": next((item.get("generated_actions", 0) for item in doctor_candidates if item.get("success")), doctor_candidates[-1].get("generated_actions", 0)),
            "candidates": doctor_candidates,
        }
        output = {"episode_index": record["episode_index"], "gamefile": record["gamefile"], "baseline_num_steps": len(steps), "doctor_anchor": doctor_anchor, "methods": methods}
        outputs.append(output)
        result = {"benchmark": "ALFWorld", "split": args.split, "model": args.model, "baseline_path": str(args.baseline), "repair_cohort": len(outputs), "summary": summarize(outputs), "records": outputs}
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{index}/{len(failures)}] episode={record['episode_index']} summary={json.dumps(summarize(outputs), ensure_ascii=False)}", flush=True)
    final = {"benchmark": "ALFWorld", "split": args.split, "model": args.model, "baseline_path": str(args.baseline), "repair_cohort": len(outputs), "summary": summarize(outputs), "records": outputs}
    args.output.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"repair_cohort": final["repair_cohort"], "summary": final["summary"]}, indent=2))


if __name__ == "__main__":
    main()
