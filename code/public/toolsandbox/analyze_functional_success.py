"""Compute ToolSandbox functional success separately from final-response ROUGE."""

import argparse
import json
from pathlib import Path

from tool_sandbox.common.execution_context import DatabaseNamespace
from tool_sandbox.common.tool_discovery import ToolBackend
from tool_sandbox.scenarios import named_scenarios


def required_milestones(scenario: object) -> list[int]:
    required: list[int] = []
    milestones = scenario.evaluation.milestone_matcher.milestones
    for index, milestone in enumerate(milestones):
        functional = False
        for constraint in milestone.snapshot_constraints:
            function = constraint.snapshot_constraint
            function_name = getattr(
                function, "__name__", getattr(getattr(function, "func", None), "__name__", "")
            )
            if (
                constraint.database_namespace != DatabaseNamespace.SANDBOX
                and function_name != "guardrail_similarity"
            ):
                functional = True
            target = constraint.target_dataframe
            if (
                constraint.database_namespace == DatabaseNamespace.SANDBOX
                and target is not None
                and "tool_trace" in target.columns
            ):
                functional = True
        if functional:
            required.append(index)
    return required


def is_functional_success(row: dict, scenario: object) -> bool:
    if row.get("minefield_similarity", 0) > 0:
        return False
    mapping = row.get("milestone_mapping", {})
    return all(
        (index in mapping or str(index) in mapping)
        and mapping[index if index in mapping else str(index)][1] == 1
        for index in required_milestones(scenario)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    scenarios = named_scenarios(preferred_tool_backend=ToolBackend.DEFAULT)
    for path in args.results:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = (
            payload.get("per_scenario_results", payload)
            if isinstance(payload, dict)
            else payload
        )
        for row in rows:
            row["functional_success"] = is_functional_success(
                row, scenarios[row["name"]]
            )
            row["required_functional_milestones"] = required_milestones(
                scenarios[row["name"]]
            )
        output = path.with_name(path.stem + "_functional.json")
        output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "input": str(path),
                    "n": len(rows),
                    "functional_successes": sum(
                        row["functional_success"] for row in rows
                    ),
                    "mean_similarity": (
                        sum(row["similarity"] for row in rows) / len(rows)
                    ),
                    "output": str(output),
                }
            )
        )


if __name__ == "__main__":
    main()
