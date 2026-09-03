from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from VRSO.formal_experiments.benchmarks.dependent_tools.env import ISSUE_TO_PATCH
from VRSO.formal_experiments.runtime.search.span import ContiguousSpan


@dataclass(frozen=True)
class RepairSpanLabel:
    canonical_repair_span: ContiguousSpan

    def to_dict(self) -> dict[str, Any]:
        return {'canonical_repair_span': self.canonical_repair_span.to_dict()}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> 'RepairSpanLabel':
        if 'canonical_repair_span' in payload:
            span = ContiguousSpan.from_dict(payload['canonical_repair_span'])
        else:
            span = ContiguousSpan(
                start_step=int(payload['repair_slice_start']),
                span_length=int(payload['h']),
            )
        return cls(canonical_repair_span=span)


class RetrievalRepairModel:
    def __init__(self) -> None:
        self.key_to_label_counts: dict[str, Counter[tuple[int, int]]] = {}
        self.memory: list[dict[str, Any]] = []
        self.default_labels: Counter[tuple[int, int]] = Counter()

    def fit(self, rows: list[dict[str, Any]]) -> None:
        buckets: dict[str, Counter[tuple[int, int]]] = defaultdict(Counter)
        memory = []
        defaults: Counter[tuple[int, int]] = Counter()
        for row in rows:
            oracle = row.get('oracle_repair_span') or {}
            if not oracle.get('recovered'):
                continue
            failure_span = ContiguousSpan.from_dict(oracle['minimal_failure_span'])
            canonical_span = ContiguousSpan.from_dict(oracle['canonical_repair_span'])
            label = (canonical_span.start_step, canonical_span.span_length)
            tokens = extract_features(row, failure_span.start_step)
            key = feature_key(tokens)
            buckets[key][label] += 1
            defaults[label] += 1
            memory.append(
                {
                    'tokens': tokens,
                    'label': {
                        'canonical_repair_span': {
                            'start_step': label[0],
                            'span_length': label[1],
                        }
                    },
                    'example_id': row.get('example_id'),
                    'failure_span_start': failure_span.start_step,
                }
            )
        self.key_to_label_counts = dict(buckets)
        self.memory = memory
        self.default_labels = defaults

    def predict(
        self,
        row: dict[str, Any],
        failure_span_start: int,
        *,
        top_k: int = 3,
    ) -> list[RepairSpanLabel]:
        tokens = extract_features(row, failure_span_start)
        key = feature_key(tokens)
        labels: Counter[tuple[int, int]] = Counter()
        if key in self.key_to_label_counts:
            labels.update(self.key_to_label_counts[key])
        else:
            query = set(tokens)
            scored: Counter[tuple[int, int]] = Counter()
            for item in self.memory:
                item_tokens = set(item['tokens'])
                union = len(query | item_tokens) or 1
                overlap = len(query & item_tokens) / union
                if overlap <= 0:
                    continue
                label = RepairSpanLabel.from_dict(item['label'])
                scored[
                    (
                        label.canonical_repair_span.start_step,
                        label.canonical_repair_span.span_length,
                    )
                ] += overlap
            labels.update(scored)
        if not labels:
            labels.update(self.default_labels)
        return [
            RepairSpanLabel(
                canonical_repair_span=ContiguousSpan(
                    start_step=span_start,
                    span_length=span_length,
                )
            )
            for (span_start, span_length), _ in labels.most_common(top_k)
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            'key_to_label_counts': {
                key: [
                    {
                        'canonical_repair_span': {
                            'start_step': label[0],
                            'span_length': label[1],
                        },
                        'count': count,
                    }
                    for label, count in counter.items()
                ]
                for key, counter in self.key_to_label_counts.items()
            },
            'memory': self.memory,
            'default_labels': [
                {
                    'canonical_repair_span': {
                        'start_step': label[0],
                        'span_length': label[1],
                    },
                    'count': count,
                }
                for label, count in self.default_labels.items()
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> 'RetrievalRepairModel':
        model = cls()
        buckets: dict[str, Counter[tuple[int, int]]] = {}
        for key, rows in payload.get('key_to_label_counts', {}).items():
            counter: Counter[tuple[int, int]] = Counter()
            for row in rows:
                if 'canonical_repair_span' in row:
                    span = ContiguousSpan.from_dict(row['canonical_repair_span'])
                    counter[(span.start_step, span.span_length)] = float(row['count'])
                else:
                    counter[(int(row['repair_slice_start']), int(row['h']))] = float(row['count'])
            buckets[key] = counter
        model.key_to_label_counts = buckets
        model.memory = list(payload.get('memory') or [])
        defaults: Counter[tuple[int, int]] = Counter()
        for row in payload.get('default_labels', []):
            if 'canonical_repair_span' in row:
                span = ContiguousSpan.from_dict(row['canonical_repair_span'])
                defaults[(span.start_step, span.span_length)] = float(row['count'])
            else:
                defaults[(int(row['repair_slice_start']), int(row['h']))] = float(row['count'])
        model.default_labels = defaults
        return model


def feature_key(tokens: list[str]) -> str:
    return '|'.join(sorted(set(tokens)))


def extract_features(row: dict[str, Any], failure_span_start: int) -> list[str]:
    task = row.get('task') or {}
    trajectory = row.get('failed_trajectory') or {}
    steps = trajectory.get('steps') or []
    tokens: list[str] = []
    final_verdict = trajectory.get('final_verdict') or {}
    if final_verdict.get('failure_reason'):
        tokens.append(f'final_reason={final_verdict["failure_reason"]}')
    for offset in range(0, 4):
        step_index = failure_span_start + offset
        if step_index >= len(steps):
            continue
        step = steps[step_index]
        tokens.extend(_step_tokens(step, task, offset))
    state = trajectory.get('state_summary') or {}
    for key in ('selected_service', 'ticket_service', 'ticket_issue', 'staged_patch', 'applied_patch'):
        tokens.append(f'state_{key}={_normalize_value(state.get(key), task)}')
    return sorted(set(tokens))


def _step_tokens(step: dict[str, Any], task: dict[str, Any], offset: int) -> list[str]:
    tokens = [f'o{offset}_tool={step.get("tool_name")}']
    result = step.get('tool_result') or {}
    if result.get('code'):
        tokens.append(f'o{offset}_code={result["code"]}')
    assistant_action = step.get('assistant_action') or {}
    if assistant_action.get('template_label'):
        tokens.append(f'o{offset}_label={assistant_action["template_label"]}')
    for key, value in (step.get('tool_args') or {}).items():
        tokens.append(f'o{offset}_arg_{key}={_normalize_value(value, task)}')
    for signal in step.get('error_signal') or []:
        tokens.append(f'o{offset}_error={signal}')
    return tokens


def _normalize_value(value: Any, task: dict[str, Any]) -> str:
    if value is None:
        return 'NONE'
    if value == task.get('target_service'):
        return 'TARGET_SERVICE'
    if value in set(task.get('service_catalog') or []):
        return 'DISTRACTOR_SERVICE'
    if value == task.get('issue_type'):
        return 'TARGET_ISSUE'
    if value in ISSUE_TO_PATCH:
        return 'DISTRACTOR_ISSUE'
    if value == task.get('expected_patch'):
        return 'TARGET_PATCH'
    if value in set(ISSUE_TO_PATCH.values()):
        return 'DISTRACTOR_PATCH'
    text = str(value)
    if text.startswith('T') and text[1:].isdigit():
        return 'TICKET_ID'
    if text.startswith('C') and text[1:].isdigit():
        return 'CUSTOMER_ID'
    return text
