from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from statistics import mean
from typing import Any, Protocol

from VRSO.formal_experiments.benchmarks.dependent_tools.env import (
    DependentToolTask,
    build_correct_plan,
)
from VRSO.formal_experiments.benchmarks.dependent_tools.model import _normalize_value
from VRSO.formal_experiments.benchmarks.dependent_tools.oracle import (
    plan_from_dicts,
    verify_repair_span_substitution,
)
from VRSO.formal_experiments.benchmarks.dependent_tools.ranking import (
    rank_dependent_tool_starts,
)
from VRSO.formal_experiments.runtime.search.span import ContiguousSpan


def _feature_value(value: Any, task: dict[str, Any]) -> str:
    if isinstance(value, (list, dict)):
        return type(value).__name__
    return _normalize_value(value, task)


def step_feature_tokens(row: dict[str, Any], step: dict[str, Any]) -> set[str]:
    task = row.get('task') or {}
    tokens: list[str] = [f'tool={step.get("tool_name")}']

    for key, value in sorted((step.get('tool_args') or {}).items()):
        tokens.append(f'arg_{key}={_feature_value(value, task)}')

    result = step.get('tool_result') or {}
    if result.get('code'):
        tokens.append(f'code={result["code"]}')

    for signal in step.get('error_signal') or []:
        tokens.append(f'err={signal}')

    state_before = step.get('state_before') or {}
    state_after = step.get('state_after') or {}
    for key, value in state_after.items():
        if state_before.get(key) != value:
            tokens.append(f'delta_{key}')
            tokens.append(f'delta_{key}={_feature_value(value, task)}')

    return set(tokens)


def query_feature_tokens(row: dict[str, Any], anchor: dict[str, Any]) -> set[str]:
    final_verdict = (row.get('failed_trajectory') or {}).get('final_verdict') or {}
    task = row.get('task') or {}
    tokens = {
        f'anchor_tool={anchor.get("tool_name")}',
        f'final_reason={final_verdict.get("failure_reason")}',
    }

    for key, value in sorted((anchor.get('tool_args') or {}).items()):
        tokens.add(f'anchor_arg_{key}={_feature_value(value, task)}')

    result = anchor.get('tool_result') or {}
    if result.get('code'):
        tokens.add(f'anchor_code={result["code"]}')

    for signal in anchor.get('error_signal') or []:
        tokens.add(f'anchor_err={signal}')

    state_before = anchor.get('state_before') or {}
    state_after = anchor.get('state_after') or {}
    for key, value in state_after.items():
        if state_before.get(key) != value:
            tokens.add(f'anchor_delta_{key}={_feature_value(value, task)}')

    return tokens


def step_index_tokens(
    row: dict[str, Any],
    step: dict[str, Any],
    anchor: dict[str, Any],
) -> set[str]:
    tokens = set(step_feature_tokens(row, step))
    relative_step = int(step['step_id']) - int(anchor['step_id'])
    tokens.add(f'relative_step={relative_step}')
    tokens.add(f'direction={"left" if relative_step < 0 else "right" if relative_step > 0 else "anchor"}')
    return tokens


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    return len(left & right) / max(len(left | right), 1)


class SpanProposer(Protocol):
    def predict_span(self, row: dict[str, Any], anchor_step: int) -> ContiguousSpan:
        ...


@dataclass
class AdjacentSimilaritySpanProposer:
    threshold: float = 0.1

    def predict_span(self, row: dict[str, Any], anchor_step: int) -> ContiguousSpan:
        steps = (row.get('failed_trajectory') or {}).get('steps') or []
        if not steps:
            return ContiguousSpan(start_step=0, span_length=1)
        tokens = [step_feature_tokens(row, step) for step in steps]
        start_step = max(0, min(anchor_step, len(steps) - 1))
        end_step = start_step

        while start_step - 1 >= 0:
            similarity = jaccard_similarity(tokens[start_step - 1], tokens[start_step])
            if similarity < self.threshold:
                break
            start_step -= 1

        while end_step + 1 < len(steps):
            similarity = jaccard_similarity(tokens[end_step], tokens[end_step + 1])
            if similarity < self.threshold:
                break
            end_step += 1

        return ContiguousSpan(
            start_step=start_step,
            span_length=end_step - start_step + 1,
        )


class StepDependencySpanProposer:
    def __init__(self) -> None:
        self.key_to_label_counts: dict[str, Counter[int]] = {}
        self.default_labels: Counter[int] = Counter()

    def fit(self, rows: list[dict[str, Any]]) -> None:
        buckets: dict[str, Counter[int]] = defaultdict(Counter)
        defaults: Counter[int] = Counter()
        for row in rows:
            oracle = row.get('oracle_repair_span') or {}
            failure_span = oracle.get('minimal_failure_span')
            if not oracle.get('recovered') or failure_span is None:
                continue
            anchor_step = int(failure_span['start_step'])
            steps = (row.get('failed_trajectory') or {}).get('steps') or []
            if anchor_step >= len(steps):
                continue
            anchor = steps[anchor_step]
            start_step = int(failure_span['start_step'])
            end_step = int(failure_span['end_step'])
            for step in steps:
                label = 1 if start_step <= int(step['step_id']) <= end_step else 0
                buckets[self._feature_key(row, step, anchor)][label] += 1
                defaults[label] += 1
        self.key_to_label_counts = dict(buckets)
        self.default_labels = defaults

    def predict_span(self, row: dict[str, Any], anchor_step: int) -> ContiguousSpan:
        steps = (row.get('failed_trajectory') or {}).get('steps') or []
        if not steps:
            return ContiguousSpan(start_step=0, span_length=1)
        anchor_step = max(0, min(anchor_step, len(steps) - 1))
        anchor = steps[anchor_step]
        inside_steps: list[int] = []
        for step in steps:
            labels = self.key_to_label_counts.get(self._feature_key(row, step, anchor))
            if labels:
                inside = labels[1] >= labels[0]
            else:
                inside = self.default_labels[1] >= self.default_labels[0]
            if inside:
                inside_steps.append(int(step['step_id']))
        if not inside_steps:
            inside_steps.append(anchor_step)
        start_step = min(inside_steps)
        end_step = max(inside_steps)
        return ContiguousSpan(
            start_step=start_step,
            span_length=end_step - start_step + 1,
        )

    def _feature_key(
        self,
        row: dict[str, Any],
        step: dict[str, Any],
        anchor: dict[str, Any],
    ) -> str:
        task = row.get('task') or {}
        final_verdict = (row.get('failed_trajectory') or {}).get('final_verdict') or {}
        tokens: list[str] = [
            f'tool={step.get("tool_name")}',
            f'anchor_tool={anchor.get("tool_name")}',
            f'relative_step={int(step["step_id"]) - int(anchor["step_id"])}',
            f'final_reason={final_verdict.get("failure_reason")}',
        ]

        for key, value in sorted((step.get('tool_args') or {}).items()):
            tokens.append(f'arg_{key}={_feature_value(value, task)}')

        result = step.get('tool_result') or {}
        if result.get('code'):
            tokens.append(f'code={result["code"]}')

        for signal in step.get('error_signal') or []:
            tokens.append(f'err={signal}')

        state_before = step.get('state_before') or {}
        state_after = step.get('state_after') or {}
        for key, value in state_after.items():
            if state_before.get(key) != value:
                tokens.append(f'delta_{key}={_feature_value(value, task)}')

        return '|'.join(sorted(tokens))


class DSAStepRelevanceSpanProposer:
    def __init__(
        self,
        *,
        top_k: int = 3,
        smoothing: float = 1.0,
    ) -> None:
        self.top_k = top_k
        self.smoothing = smoothing
        self.pair_scores: dict[str, float] = {}
        self.step_scores: dict[str, float] = {}
        self.default_pair_score = 0.0
        self.default_step_score = 0.0

    def fit(self, rows: list[dict[str, Any]]) -> None:
        positive_pairs: Counter[str] = Counter()
        negative_pairs: Counter[str] = Counter()
        positive_steps: Counter[str] = Counter()
        negative_steps: Counter[str] = Counter()

        for row in rows:
            oracle = row.get('oracle_repair_span') or {}
            failure_span = oracle.get('minimal_failure_span')
            if not oracle.get('recovered') or failure_span is None:
                continue
            start_step = int(failure_span['start_step'])
            end_step = int(failure_span['end_step'])
            steps = (row.get('failed_trajectory') or {}).get('steps') or []
            if start_step >= len(steps):
                continue
            anchor = steps[start_step]
            query_tokens = query_feature_tokens(row, anchor)
            for step in steps:
                label = 1 if start_step <= int(step['step_id']) <= end_step else 0
                index_tokens = step_index_tokens(row, step, anchor)
                step_bucket = positive_steps if label else negative_steps
                pair_bucket = positive_pairs if label else negative_pairs
                for token in index_tokens:
                    step_bucket[token] += 1
                for query_token in query_tokens:
                    for index_token in index_tokens:
                        pair_bucket[f'{query_token}>>{index_token}'] += 1

        self.step_scores = self._log_odds_scores(positive_steps, negative_steps)
        self.pair_scores = self._log_odds_scores(positive_pairs, negative_pairs)
        self.default_step_score = 0.0
        self.default_pair_score = 0.0

    def predict_span(self, row: dict[str, Any], anchor_step: int) -> ContiguousSpan:
        steps = (row.get('failed_trajectory') or {}).get('steps') or []
        if not steps:
            return ContiguousSpan(start_step=0, span_length=1)

        anchor_step = max(0, min(anchor_step, len(steps) - 1))
        anchor = steps[anchor_step]
        query_tokens = query_feature_tokens(row, anchor)
        scored_steps: list[tuple[int, float]] = []
        for step in steps:
            index_tokens = step_index_tokens(row, step, anchor)
            step_score = mean(
                self.step_scores.get(token, self.default_step_score)
                for token in index_tokens
            )
            pair_values = [
                self.pair_scores.get(
                    f'{query_token}>>{index_token}',
                    self.default_pair_score,
                )
                for query_token in query_tokens
                for index_token in index_tokens
            ]
            pair_score = mean(pair_values) if pair_values else 0.0
            score = step_score + pair_score
            if int(step['step_id']) == anchor_step:
                score += 0.5
            scored_steps.append((int(step['step_id']), score))

        selected = sorted(
            scored_steps,
            key=lambda item: (item[1], -abs(item[0] - anchor_step)),
            reverse=True,
        )[: max(1, min(self.top_k, len(scored_steps)))]
        chosen_steps = sorted({anchor_step, *[step_id for step_id, _ in selected]})
        start_step = min(chosen_steps)
        end_step = max(chosen_steps)
        return ContiguousSpan(
            start_step=start_step,
            span_length=end_step - start_step + 1,
        )

    def _log_odds_scores(
        self,
        positive_counts: Counter[str],
        negative_counts: Counter[str],
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        keys = set(positive_counts) | set(negative_counts)
        for key in keys:
            positive = positive_counts.get(key, 0)
            negative = negative_counts.get(key, 0)
            scores[key] = math.log(
                (positive + self.smoothing) / (negative + self.smoothing)
            )
        return scores


class StepDependencyHeuristicSpanProposer:
    _BASE_SIGNALS = {
        'unexpected_tool',
        'wrong_target_service',
        'ticket_bound_to_wrong_service',
        'ticket_bound_to_wrong_issue',
        'diagnostics_missing_or_stale',
        'diagnosed_wrong_issue',
        'wrong_patch_code',
    }
    _STATE_SIGNALS = {
        'state_selected_service_off_target',
        'state_ticket_service_off_target',
        'state_ticket_issue_off_target',
        'state_staged_patch_off_target',
        'state_diagnosed_issue_off_target',
    }
    _PRODUCER_TOOLS = {
        'select_service',
        'create_ticket',
        'run_diagnostics',
        'stage_patch',
        'add_note',
    }

    def predict_span(self, row: dict[str, Any], anchor_step: int) -> ContiguousSpan:
        task = DependentToolTask(**row['task'])
        expected_plan = build_correct_plan(task)
        steps = (row.get('failed_trajectory') or {}).get('steps') or []
        inside_steps: list[int] = []
        for step in steps:
            step_id = int(step['step_id'])
            expected = expected_plan[step_id] if step_id < len(expected_plan) else None
            if expected is None:
                continue
            _, signals = self._score(step=step, expected=expected, task=task)
            signal_set = set(signals)
            tool_name = str(step.get('tool_name') or '')
            is_inside = bool(signal_set & self._BASE_SIGNALS)
            if tool_name in self._PRODUCER_TOOLS and signal_set & self._STATE_SIGNALS:
                is_inside = True
            if is_inside and tool_name in self._PRODUCER_TOOLS:
                inside_steps.append(step_id)
        if not inside_steps:
            inside_steps.append(anchor_step)
        start_step = min(inside_steps)
        end_step = max(inside_steps)
        return ContiguousSpan(
            start_step=start_step,
            span_length=end_step - start_step + 1,
        )

    @staticmethod
    def _score(
        *,
        step: dict[str, Any],
        expected: Any,
        task: DependentToolTask,
    ) -> tuple[float, list[str]]:
        from VRSO.formal_experiments.benchmarks.dependent_tools.ranking import score_failed_step

        return score_failed_step(step, expected=expected, task=task)


def tune_adjacent_similarity_threshold(
    *,
    train_rows: list[dict[str, Any]],
    threshold_grid: list[float],
) -> float:
    best_threshold = threshold_grid[0]
    best_exact = -1.0
    best_avg_span_length = float('inf')
    for threshold in threshold_grid:
        proposer = AdjacentSimilaritySpanProposer(threshold=threshold)
        metrics = evaluate_span_proposer(
            rows=train_rows,
            proposer=proposer,
            anchor_mode='oracle',
            top_k_anchors=1,
        )
        exact = float(metrics['exact_span_match'])
        avg_span_length = float(metrics['avg_predicted_span_length'])
        if exact > best_exact or (exact == best_exact and avg_span_length < best_avg_span_length):
            best_threshold = threshold
            best_exact = exact
            best_avg_span_length = avg_span_length
    return best_threshold


def tune_dsa_top_k(
    *,
    train_rows: list[dict[str, Any]],
    top_k_grid: list[int],
) -> int:
    best_top_k = top_k_grid[0]
    best_exact = -1.0
    best_avg_span_length = float('inf')
    for top_k in top_k_grid:
        proposer = DSAStepRelevanceSpanProposer(top_k=top_k)
        proposer.fit(train_rows)
        metrics = evaluate_span_proposer(
            rows=train_rows,
            proposer=proposer,
            anchor_mode='oracle',
            top_k_anchors=1,
        )
        exact = float(metrics['exact_span_match'])
        avg_span_length = float(metrics['avg_predicted_span_length'])
        if exact > best_exact or (exact == best_exact and avg_span_length < best_avg_span_length):
            best_top_k = top_k
            best_exact = exact
            best_avg_span_length = avg_span_length
    return best_top_k


def evaluate_span_proposer(
    *,
    rows: list[dict[str, Any]],
    proposer: SpanProposer,
    anchor_mode: str,
    top_k_anchors: int,
) -> dict[str, Any]:
    exact_matches = 0
    oracle_contained = 0
    recoveries = 0
    chosen_anchor_hits = 0
    proposal_lengths: list[int] = []
    search_calls: list[int] = []
    per_template: dict[str, Counter[str]] = defaultdict(Counter)

    for row in rows:
        template = str(row.get('failure_template'))
        oracle = row.get('oracle_repair_span') or {}
        oracle_span_payload = oracle.get('minimal_failure_span')
        if not oracle.get('recovered') or oracle_span_payload is None:
            continue
        oracle_span = ContiguousSpan.from_dict(oracle_span_payload)
        candidate_anchors = _candidate_anchors(
            row,
            anchor_mode=anchor_mode,
            top_k_anchors=top_k_anchors,
            oracle_span=oracle_span,
        )

        recovered = False
        exact = False
        contains = False
        chosen_span: ContiguousSpan | None = None
        chosen_anchor: int | None = None

        for anchor_step in candidate_anchors:
            proposed_span = proposer.predict_span(row, anchor_step)
            chosen_span = proposed_span
            chosen_anchor = anchor_step
            exact = (
                proposed_span.start_step == oracle_span.start_step
                and proposed_span.end_step == oracle_span.end_step
            )
            contains = (
                proposed_span.start_step <= oracle_span.start_step
                and proposed_span.end_step >= oracle_span.end_step
            )
            if exact:
                recovered = True
                break
            recovered = _verify_predicted_span(row, proposed_span)
            if recovered:
                break

        if chosen_span is None or chosen_anchor is None:
            continue

        exact_matches += int(exact)
        oracle_contained += int(contains)
        recoveries += int(recovered)
        chosen_anchor_hits += int(chosen_anchor == oracle_span.start_step)
        proposal_lengths.append(chosen_span.span_length)
        search_calls.append(len(candidate_anchors))

        per_template[template]['examples'] += 1
        per_template[template]['exact_span_match'] += int(exact)
        per_template[template]['oracle_span_contained'] += int(contains)
        per_template[template]['verified_recoverability'] += int(recovered)
        per_template[template]['anchor_hit'] += int(chosen_anchor == oracle_span.start_step)

    total = max(len(rows), 1)
    return {
        'examples': len(rows),
        'anchor_mode': anchor_mode,
        'top_k_anchors': top_k_anchors,
        'exact_span_match': exact_matches / total,
        'oracle_span_contained': oracle_contained / total,
        'verified_recoverability': recoveries / total,
        'chosen_anchor_hit_rate': chosen_anchor_hits / total,
        'avg_predicted_span_length': mean(proposal_lengths) if proposal_lengths else 0.0,
        'avg_anchor_attempts': mean(search_calls) if search_calls else 0.0,
        'by_template': {
            template: {
                'examples': counter['examples'],
                'exact_span_match': counter['exact_span_match'] / max(counter['examples'], 1),
                'oracle_span_contained': counter['oracle_span_contained'] / max(counter['examples'], 1),
                'verified_recoverability': counter['verified_recoverability'] / max(counter['examples'], 1),
                'chosen_anchor_hit_rate': counter['anchor_hit'] / max(counter['examples'], 1),
            }
            for template, counter in sorted(per_template.items())
        },
    }


def _candidate_anchors(
    row: dict[str, Any],
    *,
    anchor_mode: str,
    top_k_anchors: int,
    oracle_span: ContiguousSpan,
) -> list[int]:
    if anchor_mode == 'oracle':
        return [oracle_span.start_step]
    if anchor_mode == 'ranked':
        ranked = rank_dependent_tool_starts(row, top_k=top_k_anchors)
        anchors = [int(candidate['step_id']) for candidate in ranked]
        return anchors or [oracle_span.start_step]
    raise ValueError(f'Unknown anchor_mode: {anchor_mode}')


def _verify_predicted_span(row: dict[str, Any], failure_span: ContiguousSpan) -> bool:
    task = DependentToolTask(**row['task'])
    failed_plan = plan_from_dicts(row['failed_plan'])
    correct_plan = plan_from_dicts(row['correct_plan'])
    if failure_span.end_step >= len(failed_plan):
        return False
    canonical_repair_span = ContiguousSpan(
        start_step=failure_span.start_step,
        span_length=failure_span.span_length,
    )
    attempt = verify_repair_span_substitution(
        task=task,
        failed_plan=failed_plan,
        failure_span=failure_span,
        canonical_repair_span=canonical_repair_span,
        correct_plan=correct_plan,
    )
    return bool(attempt.get('recovered'))
