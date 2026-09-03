#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, center - margin), min(1.0, center + margin))


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    total = 0.0
    for i in range(0, k + 1):
        total += math.comb(n, i)
    p = 2.0 * total / (2.0**n)
    return min(1.0, p)


def summarize(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data["records"]
    methods = ["full_retry", "fixed_rollback_1", "fixed_rollback_3", "doctor_b1", "doctor_b3"]
    method_stats: dict[str, Any] = {}
    outcomes: dict[str, list[bool | None]] = {method: [] for method in methods}
    for record in records:
        for method in methods:
            item = record.get("methods", {}).get(method)
            if item is None:
                outcomes[method].append(None)
            elif item.get("runner_error") is not None:
                outcomes[method].append(None)
            else:
                outcomes[method].append(bool(item.get("success")))
    for method in methods:
        completed = [value for value in outcomes[method] if value is not None]
        successes = sum(1 for value in completed if value)
        low, high = wilson_interval(successes, len(completed))
        rows = [record.get("methods", {}).get(method, {}) for record in records]
        clean_rows = [row for row in rows if row.get("runner_error") is None]
        method_stats[method] = {
            "successes": successes,
            "completed": len(completed),
            "rate": successes / len(completed) if completed else 0.0,
            "wilson_95": [low, high],
            "runner_errors": len(records) - len(completed),
            "mean_kept_actions": sum(row.get("kept_actions", 0) for row in clean_rows) / len(clean_rows) if clean_rows else 0.0,
            "mean_generated_actions": sum(row.get("generated_actions", 0) for row in clean_rows) / len(clean_rows) if clean_rows else 0.0,
        }
    paired: dict[str, Any] = {}
    for first, second in combinations(methods, 2):
        both = first_only = second_only = neither = usable = 0
        for a, b in zip(outcomes[first], outcomes[second]):
            if a is None or b is None:
                continue
            usable += 1
            if a and b:
                both += 1
            elif a and not b:
                first_only += 1
            elif b and not a:
                second_only += 1
            else:
                neither += 1
        paired[f"{first}_vs_{second}"] = {
            "usable_pairs": usable,
            "first_only": first_only,
            "second_only": second_only,
            "both": both,
            "neither": neither,
            "exact_two_sided_p": exact_mcnemar_p(first_only, second_only),
        }
    return {
        "benchmark": data.get("benchmark"),
        "split": data.get("split"),
        "model": data.get("model"),
        "baseline_path": data.get("baseline_path"),
        "repair_cohort": len(records),
        "methods": method_stats,
        "paired_comparisons": paired,
        "certificate_scope": "Verifier-certified local recovery from regenerated suffixes; exact MRS minimality is evaluated in the controlled exhaustive audit.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repair", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    summary = summarize(args.repair)
    completed = [record for record in baseline["records"] if record.get("runner_error") is None]
    successes = sum(1 for record in completed if record.get("success"))
    low, high = wilson_interval(successes, len(completed))
    summary["baseline"] = {
        "episodes_completed": len(completed),
        "successes": successes,
        "success_rate": successes / len(completed) if completed else 0.0,
        "wilson_95": [low, high],
        "failures": len(completed) - successes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
