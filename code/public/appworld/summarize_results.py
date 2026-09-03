#!/usr/bin/env python3
"""Summarize AppWorld matched repair results with paired statistics."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BASE_OUTPUT = (
    ROOT / "experiments" / "outputs" / "simplified_full_code_agent" / "mrs"
)
REPAIR_OUTPUT = ROOT / "mrs_experiments" / "outputs"
MODELS = ("deepseek-v3", "qwen3-max")
DATASETS = ("dev", "test_normal")
METHODS = (
    "full_retry",
    "fixed_rollback_1",
    "fixed_rollback_3",
    "doctor_b1",
    "doctor_b3",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / total + z * z / (4 * total * total)
        )
        / denominator
    )
    return center - margin, center + margin


def exact_mcnemar(a: list[bool], b: list[bool]) -> dict[str, Any]:
    a_only = sum(x and not y for x, y in zip(a, b, strict=True))
    b_only = sum(y and not x for x, y in zip(a, b, strict=True))
    both = sum(x and y for x, y in zip(a, b, strict=True))
    neither = sum(not x and not y for x, y in zip(a, b, strict=True))
    discordant = a_only + b_only
    if discordant == 0:
        p_value = 1.0
    else:
        smaller = min(a_only, b_only)
        one_tail = sum(
            math.comb(discordant, index) for index in range(smaller + 1)
        ) / (2**discordant)
        p_value = min(1.0, 2 * one_tail)
    return {
        "a_only": a_only,
        "b_only": b_only,
        "both": both,
        "neither": neither,
        "exact_two_sided_p": p_value,
    }


def method_success(task: dict[str, Any], method: str) -> bool:
    return bool(task["methods"][method]["success"])


def selected_candidate(method_data: dict[str, Any]) -> dict[str, Any]:
    if method_data["method"] != "doctor_b3":
        return method_data
    candidates = method_data["candidates"]
    for candidate in candidates:
        if candidate["success"]:
            return candidate
    return candidates[-1]


def summarize_model(model: str, dataset: str) -> dict[str, Any]:
    baseline = read_json(
        BASE_OUTPUT / model / dataset / "evaluations" / f"{dataset}.json"
    )
    failures = {
        task_id: evaluation
        for task_id, evaluation in baseline["individual"].items()
        if not evaluation["success"]
    }
    task_results = {}
    runner_errors = {}
    for task_id in failures:
        output_root = REPAIR_OUTPUT / model
        if dataset != "dev":
            output_root = REPAIR_OUTPUT / dataset / model
        path = output_root / "tasks" / f"{task_id}.json"
        if not path.exists():
            continue
        task = read_json(path)
        if task.get("runner_error"):
            runner_errors[task_id] = task["runner_error"]
            continue
        task_results[task_id] = task
    total = len(failures)
    complete = len(task_results)
    methods: dict[str, Any] = {}
    ordered_task_ids = sorted(task_results)
    for method in METHODS:
        values = [method_success(task_results[task_id], method) for task_id in ordered_task_ids]
        successes = sum(values)
        low, high = wilson(successes, complete)
        selected = [
            selected_candidate(task_results[task_id]["methods"][method])
            for task_id in ordered_task_ids
        ]
        regenerated = [item["regenerated_interactions"] for item in selected]
        api_calls = [item["api_calls_total"] for item in selected]
        methods[method] = {
            "successes": successes,
            "total": complete,
            "rate": successes / complete if complete else 0.0,
            "wilson_95": [low, high],
            "mean_regenerated_interactions": (
                statistics.mean(regenerated) if regenerated else 0.0
            ),
            "median_regenerated_interactions": (
                statistics.median(regenerated) if regenerated else 0.0
            ),
            "mean_total_api_calls": statistics.mean(api_calls) if api_calls else 0.0,
            "median_total_api_calls": statistics.median(api_calls) if api_calls else 0.0,
        }
        if method == "doctor_b3":
            attempts = [
                task_results[task_id]["methods"][method]["attempts_used"]
                for task_id in ordered_task_ids
            ]
            methods[method]["mean_attempts_used"] = statistics.mean(attempts)
    comparisons = {}
    for first, second in [
        ("doctor_b3", "full_retry"),
        ("doctor_b3", "doctor_b1"),
        ("doctor_b3", "fixed_rollback_1"),
        ("doctor_b3", "fixed_rollback_3"),
    ]:
        first_values = [
            method_success(task_results[task_id], first) for task_id in ordered_task_ids
        ]
        second_values = [
            method_success(task_results[task_id], second) for task_id in ordered_task_ids
        ]
        comparisons[f"{first}_vs_{second}"] = exact_mcnemar(first_values, second_values)
    interaction_counts = [
        task_results[task_id]["baseline_num_interactions"] for task_id in ordered_task_ids
    ]
    doctor_anchors = [
        task_results[task_id]["methods"]["doctor_b3"]["anchor"]
        for task_id in ordered_task_ids
    ]
    manifest = []
    for task_id, evaluation in failures.items():
        task = task_results.get(task_id)
        manifest.append(
            {
                "task_id": task_id,
                "difficulty": evaluation["difficulty"],
                "baseline_failure_requirements": [
                    item["requirement"] for item in evaluation["failures"]
                ],
                "baseline_num_interactions": (
                    task["baseline_num_interactions"] if task else None
                ),
                "doctor_anchor": (
                    task["methods"]["doctor_b3"]["anchor"] if task else None
                ),
            }
        )
    manifest_path = (
        ROOT / "mrs_experiments" / "manifests" / f"{model}_failed_{dataset}.json"
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return {
        "model": model,
        "dataset": dataset,
        "baseline": {
            "tasks": len(baseline["individual"]),
            "successes": len(baseline["individual"]) - total,
            "failures": total,
            "tgc": baseline["aggregate"]["task_goal_completion"],
            "sgc": baseline["aggregate"]["scenario_goal_completion"],
        },
        "expected_failure_tasks": total,
        "completed_repair_tasks": complete,
        "missing_tasks": sorted(set(failures) - set(task_results) - set(runner_errors)),
        "runner_errors": runner_errors,
        "baseline_failure_interactions": {
            "mean": statistics.mean(interaction_counts) if interaction_counts else 0.0,
            "median": statistics.median(interaction_counts) if interaction_counts else 0.0,
        },
        "doctor_anchor": {
            "mean": statistics.mean(doctor_anchors) if doctor_anchors else 0.0,
            "median": statistics.median(doctor_anchors) if doctor_anchors else 0.0,
        },
        "methods": methods,
        "paired_comparisons": comparisons,
    }


def markdown(summary: dict[str, Any], models: tuple[str, ...]) -> str:
    lines = [
        "# AppWorld matched checkpoint-repair results",
        "",
        "Repair unit: AppWorld environment interaction (Python code block). "
        "These are localized checkpoint repairs, not strict minimality certificates.",
        "",
    ]
    for model in models:
        result = summary["models"][model]
        baseline = result["baseline"]
        lines += [
            f"## {model}",
            "",
            f"Baseline: {baseline['successes']}/{baseline['tasks']} successful "
            f"(TGC {baseline['tgc']:.1f}%, SGC {baseline['sgc']:.1f}%).",
            f"Repair cohort complete: {result['completed_repair_tasks']}/"
            f"{result['expected_failure_tasks']}.",
            "",
            "| Method | Recovery | Rate | Wilson 95% CI | Mean regenerated interactions | Mean API calls |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for method in METHODS:
            data = result["methods"][method]
            low, high = data["wilson_95"]
            lines.append(
                f"| {method} | {data['successes']}/{data['total']} | "
                f"{100 * data['rate']:.1f}% | "
                f"[{100 * low:.1f}, {100 * high:.1f}] | "
                f"{data['mean_regenerated_interactions']:.2f} | "
                f"{data['mean_total_api_calls']:.1f} |"
            )
        lines += ["", "Paired exact McNemar comparisons:", ""]
        for name, data in result["paired_comparisons"].items():
            lines.append(
                f"- {name}: first-only={data['a_only']}, "
                f"second-only={data['b_only']}, both={data['both']}, "
                f"neither={data['neither']}, p={data['exact_two_sided_p']:.6g}"
            )
        if result["missing_tasks"] or result["runner_errors"]:
            lines += [
                "",
                f"Missing: {result['missing_tasks']}",
                f"Runner errors: {result['runner_errors']}",
            ]
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, default="dev")
    parser.add_argument("--model", choices=MODELS, action="append")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = tuple(args.model or MODELS)
    summary = {
        "dataset": args.dataset,
        "models": {model: summarize_model(model, args.dataset) for model in models},
        "certificate_scope": (
            "Verifier-certified local recovery from regenerated suffixes; exact MRS "
            "minimality is evaluated in the controlled exhaustive audit."
        ),
    }
    suffix = "" if args.dataset == "dev" else f"_{args.dataset}"
    output_json = ROOT / "mrs_experiments" / f"summary{suffix}.json"
    output_md = ROOT / "mrs_experiments" / f"RESULTS{suffix}.md"
    output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    output_md.write_text(markdown(summary, models))
    print(output_md.read_text())


if __name__ == "__main__":
    main()
