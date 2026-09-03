from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from statistics import mean
from typing import Any

from VRSO.formal_experiments.benchmarks.dependent_tools.env import (
    DependentToolTask,
    build_correct_plan,
)
from VRSO.formal_experiments.benchmarks.dependent_tools.oracle import (
    plan_from_dicts,
    verify_repair_span_substitution,
)
from VRSO.formal_experiments.benchmarks.dependent_tools.ranking import score_failed_step
from VRSO.formal_experiments.benchmarks.dependent_tools.span_proposer import (
    DSAStepRelevanceSpanProposer,
)
from VRSO.formal_experiments.runtime.search.span import ContiguousSpan


@dataclass(frozen=True)
class AnchorCandidateV2:
    step_id: int
    combined_score: float
    heuristic_score: float
    prm_drop_score: float
    anchor_proxy_score: float
    anomaly_score: float
    signals: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            'step_id': self.step_id,
            'combined_score': self.combined_score,
            'heuristic_score': self.heuristic_score,
            'prm_drop_score': self.prm_drop_score,
            'anchor_proxy_score': self.anchor_proxy_score,
            'anomaly_score': self.anomaly_score,
            'signals': self.signals,
        }


@dataclass(frozen=True)
class DoctorSpanProposalV2:
    anchor: AnchorCandidateV2
    proposed_span: ContiguousSpan
    verified_recoverable: bool
    exact_match: bool
    oracle_span_contained: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            'anchor': self.anchor.to_dict(),
            'proposed_span': self.proposed_span.to_dict(),
            'verified_recoverable': self.verified_recoverable,
            'exact_match': self.exact_match,
            'oracle_span_contained': self.oracle_span_contained,
        }


class HashedLogisticV2:
    def __init__(
        self,
        *,
        buckets: int = 4096,
        learning_rate: float = 0.08,
        epochs: int = 12,
        smoothing: float = 1e-5,
    ) -> None:
        self.buckets = buckets
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.smoothing = smoothing
        self.weights = [0.0] * buckets

    def _bucket(self, token: str) -> int:
        return hash(token) % self.buckets

    def _indices(self, tokens: list[str]) -> list[int]:
        return [self._bucket(token) for token in tokens]

    def predict_proba(self, tokens: list[str]) -> float:
        raw = sum(self.weights[index] for index in self._indices(tokens))
        if raw >= 0:
            return 1.0 / (1.0 + math.exp(-raw))
        exp_raw = math.exp(raw)
        return exp_raw / (1.0 + exp_raw)

    def fit(self, examples: list[tuple[list[str], int]]) -> None:
        for _ in range(self.epochs):
            for tokens, label in examples:
                pred = self.predict_proba(tokens)
                error = pred - float(label)
                for index in self._indices(tokens):
                    self.weights[index] -= self.learning_rate * (error + self.smoothing * self.weights[index])


class PrefixHealthProxyPRMV2:
    """A lightweight prefix critic that approximates whether rollout is still on-track.

    This is a feasibility-stage proxy for the stronger PRM described in the paper plan.
    It learns from oracle minimal-span labels on the controlled benchmark and outputs a
    per-prefix health score whose drop is later used as an anchor prior.
    """

    def __init__(self, *, buckets: int = 4096, epochs: int = 12) -> None:
        self.model = HashedLogisticV2(buckets=buckets, epochs=epochs)

    def fit(self, rows: list[dict[str, Any]]) -> None:
        examples: list[tuple[list[str], int]] = []
        for row in rows:
            oracle_span = _oracle_failure_span(row)
            steps = (row.get('failed_trajectory') or {}).get('steps') or []
            if oracle_span is None or not steps:
                continue
            for prefix_end in range(-1, len(steps)):
                label = 1 if prefix_end < oracle_span.start_step else 0
                examples.append((prefix_feature_tokens_v2(row, prefix_end), label))
        self.model.fit(examples)

    def health_drop_scores(self, row: dict[str, Any]) -> list[float]:
        steps = (row.get('failed_trajectory') or {}).get('steps') or []
        if not steps:
            return []
        health = [
            self.model.predict_proba(prefix_feature_tokens_v2(row, prefix_end))
            for prefix_end in range(-1, len(steps))
        ]
        scores: list[float] = []
        for step_id in range(len(steps)):
            before = health[step_id]
            after = health[step_id + 1]
            scores.append(max(before - after, 0.0))
        return scores


class AnchorProxyClassifierV2:
    def __init__(self, *, buckets: int = 4096, epochs: int = 12) -> None:
        self.model = HashedLogisticV2(buckets=buckets, epochs=epochs)

    def fit(self, rows: list[dict[str, Any]]) -> None:
        examples: list[tuple[list[str], int]] = []
        for row in rows:
            oracle_span = _oracle_failure_span(row)
            steps = (row.get('failed_trajectory') or {}).get('steps') or []
            if oracle_span is None or not steps:
                continue
            for step_id in range(len(steps)):
                label = 1 if step_id == oracle_span.start_step else 0
                examples.append((step_feature_tokens_v2(row, step_id), label))
        self.model.fit(examples)

    def predict_scores(self, row: dict[str, Any]) -> list[float]:
        steps = (row.get('failed_trajectory') or {}).get('steps') or []
        return [self.model.predict_proba(step_feature_tokens_v2(row, step_id)) for step_id in range(len(steps))]


class DoctorModelV2:
    def __init__(
        self,
        *,
        dsa_top_k: int = 2,
        anchor_buckets: int = 4096,
        anchor_epochs: int = 12,
        w_heuristic: float = 0.35,
        w_prm_drop: float = 0.30,
        w_anchor_proxy: float = 0.25,
        w_anomaly: float = 0.10,
    ) -> None:
        self.prm_proxy = PrefixHealthProxyPRMV2(buckets=anchor_buckets, epochs=anchor_epochs)
        self.anchor_proxy = AnchorProxyClassifierV2(buckets=anchor_buckets, epochs=anchor_epochs)
        self.span_proposer = DSAStepRelevanceSpanProposer(top_k=dsa_top_k)
        self.w_heuristic = w_heuristic
        self.w_prm_drop = w_prm_drop
        self.w_anchor_proxy = w_anchor_proxy
        self.w_anomaly = w_anomaly

    def fit(self, rows: list[dict[str, Any]]) -> None:
        self.prm_proxy.fit(rows)
        self.anchor_proxy.fit(rows)
        self.span_proposer.fit(rows)

    def rank_anchor_candidates(self, row: dict[str, Any], *, top_k: int = 5) -> list[AnchorCandidateV2]:
        task = DependentToolTask(**row['task'])
        expected_plan = build_correct_plan(task)
        steps = (row.get('failed_trajectory') or {}).get('steps') or []
        if not steps:
            return []

        heuristic_scores: list[float] = []
        signal_rows: list[list[str]] = []
        anomaly_scores: list[float] = []
        for step in steps:
            step_id = int(step['step_id'])
            expected = expected_plan[step_id] if step_id < len(expected_plan) else None
            heuristic_score, signals = score_failed_step(step, expected=expected, task=task)
            heuristic_scores.append(heuristic_score)
            signal_rows.append(signals)
            anomaly_scores.append(step_anomaly_score_v2(step, signals=signals))

        prm_drop_scores = self.prm_proxy.health_drop_scores(row)
        anchor_proxy_scores = self.anchor_proxy.predict_scores(row)

        heuristic_norm = _normalize_scores(heuristic_scores)
        prm_norm = _normalize_scores(prm_drop_scores)
        anchor_norm = _normalize_scores(anchor_proxy_scores)
        anomaly_norm = _normalize_scores(anomaly_scores)

        ranked: list[AnchorCandidateV2] = []
        for step_id in range(len(steps)):
            combined = (
                self.w_heuristic * heuristic_norm[step_id]
                + self.w_prm_drop * prm_norm[step_id]
                + self.w_anchor_proxy * anchor_norm[step_id]
                + self.w_anomaly * anomaly_norm[step_id]
            )
            ranked.append(
                AnchorCandidateV2(
                    step_id=step_id,
                    combined_score=combined,
                    heuristic_score=heuristic_scores[step_id],
                    prm_drop_score=prm_drop_scores[step_id],
                    anchor_proxy_score=anchor_proxy_scores[step_id],
                    anomaly_score=anomaly_scores[step_id],
                    signals=signal_rows[step_id],
                )
            )
        ranked.sort(key=lambda item: (item.combined_score, item.anchor_proxy_score, -item.step_id), reverse=True)
        return ranked[:top_k]

    def propose_spans(self, row: dict[str, Any], *, top_k_anchors: int = 5) -> list[DoctorSpanProposalV2]:
        oracle_span = _oracle_failure_span(row)
        proposals: list[DoctorSpanProposalV2] = []
        for anchor in self.rank_anchor_candidates(row, top_k=top_k_anchors):
            span = self.span_proposer.predict_span(row, anchor.step_id)
            exact = False
            contains = False
            if oracle_span is not None:
                exact = span.start_step == oracle_span.start_step and span.end_step == oracle_span.end_step
                contains = span.start_step <= oracle_span.start_step and span.end_step >= oracle_span.end_step
            proposals.append(
                DoctorSpanProposalV2(
                    anchor=anchor,
                    proposed_span=span,
                    verified_recoverable=verify_candidate_span_v2(row, span),
                    exact_match=exact,
                    oracle_span_contained=contains,
                )
            )
        return proposals


def _oracle_failure_span(row: dict[str, Any]) -> ContiguousSpan | None:
    oracle = row.get('oracle_repair_span') or {}
    span = oracle.get('minimal_failure_span')
    if span is None:
        return None
    return ContiguousSpan.from_dict(span)


def _normalize_scores(values: list[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if abs(high - low) < 1e-8:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def prefix_feature_tokens_v2(row: dict[str, Any], prefix_end: int) -> list[str]:
    steps = (row.get('failed_trajectory') or {}).get('steps') or []
    tokens = ['bias']
    if prefix_end < 0:
        tokens.append('empty_prefix')
        return tokens

    prefix_steps = steps[: prefix_end + 1]
    last = prefix_steps[-1]
    tokens.append(f'last_tool={last.get("tool_name") or "none"}')
    result = last.get('tool_result') or {}
    tokens.append(f'last_ok={result.get("ok", True)}')
    if result.get('code'):
        tokens.append(f'last_code={result["code"]}')

    tool_counts = Counter(str(step.get('tool_name') or 'none') for step in prefix_steps)
    for tool_name, count in sorted(tool_counts.items()):
        tokens.append(f'seen_tool={tool_name}')
        tokens.append(f'tool_count:{tool_name}={min(count, 3)}')

    error_count = sum(1 for step in prefix_steps if not (step.get('tool_result') or {}).get('ok', True))
    tokens.append(f'prefix_errors={min(error_count, 3)}')

    delta_counts: Counter[str] = Counter()
    for step in prefix_steps:
        delta_counts.update(changed_state_keys_v2(step))
    for key, count in sorted(delta_counts.items()):
        tokens.append(f'delta_key={key}')
        tokens.append(f'delta_count:{key}={min(count, 3)}')
    return tokens


def step_feature_tokens_v2(row: dict[str, Any], step_id: int) -> list[str]:
    steps = (row.get('failed_trajectory') or {}).get('steps') or []
    if not steps:
        return ['bias']
    step = steps[max(0, min(step_id, len(steps) - 1))]
    tokens = ['bias']
    tokens.append(f'tool={step.get("tool_name") or "none"}')
    result = step.get('tool_result') or {}
    tokens.append(f'ok={result.get("ok", True)}')
    if result.get('code'):
        tokens.append(f'code={result["code"]}')
    for key, value in sorted((step.get('tool_args') or {}).items()):
        tokens.append(f'arg_key={key}')
        tokens.append(f'arg_type:{key}={type(value).__name__}')
    for key in changed_state_keys_v2(step):
        tokens.append(f'delta_key={key}')
    for signal in step.get('error_signal') or []:
        tokens.append(f'error_signal={signal}')
    if step_id > 0:
        prev_tool = str(steps[step_id - 1].get('tool_name') or 'none')
        tokens.append(f'prev_tool={prev_tool}')
    if step_id + 1 < len(steps):
        next_tool = str(steps[step_id + 1].get('tool_name') or 'none')
        tokens.append(f'next_tool={next_tool}')
    return tokens


def changed_state_keys_v2(step: dict[str, Any]) -> list[str]:
    before = step.get('state_before') or {}
    after = step.get('state_after') or {}
    return sorted(key for key in set(before) | set(after) if before.get(key) != after.get(key))


def step_anomaly_score_v2(step: dict[str, Any], *, signals: list[str] | None = None) -> float:
    result = step.get('tool_result') or {}
    score = 0.0
    if result.get('ok') is False:
        score += 1.0
    score += 0.25 * len(step.get('error_signal') or [])
    score += 0.1 * len(changed_state_keys_v2(step))
    score += 0.1 * len(signals or [])
    return score


def verify_candidate_span_v2(row: dict[str, Any], failure_span: ContiguousSpan) -> bool:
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
