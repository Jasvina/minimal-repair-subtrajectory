from __future__ import annotations

from collections import Counter, defaultdict
import random
from pathlib import Path
from typing import Any

from VRSO.formal_experiments.benchmarks.dependent_tools.env import DependentToolTask
from VRSO.formal_experiments.benchmarks.dependent_tools.model import (
    RepairSpanLabel,
    RetrievalRepairModel,
)
from VRSO.formal_experiments.benchmarks.dependent_tools.oracle import (
    generate_examples,
    plan_from_dicts,
    verify_repair_span_substitution,
)
from VRSO.formal_experiments.benchmarks.dependent_tools.ranking import (
    rank_dependent_tool_starts,
)
from VRSO.formal_experiments.runtime.io.save_utils import load_json, load_jsonl, save_json, save_jsonl
from VRSO.formal_experiments.runtime.search.span import ContiguousSpan


def _oracle_repair_span(row: dict[str, Any]) -> dict[str, Any]:
    oracle = row.get('oracle_repair_span')
    if oracle is not None:
        return oracle

    legacy = row.get('oracle_repair') or {}
    if not legacy:
        return {}
    if not legacy.get('recovered'):
        return {
            'recovered': False,
            'minimal_failure_span': None,
            'canonical_repair_span': None,
            'minimal_span_length': None,
            'repair_plan': legacy.get('repair_plan'),
            'num_search_calls': legacy.get('num_search_calls', 0),
            'attempt': legacy.get('attempt'),
        }
    failure_span = ContiguousSpan(
        start_step=int(legacy['candidate_start']),
        span_length=int(legacy['h']),
    )
    canonical_span = ContiguousSpan(
        start_step=int(legacy['repair_slice_start']),
        span_length=int(legacy['h']),
    )
    return {
        'recovered': True,
        'minimal_failure_span': failure_span.to_dict(),
        'canonical_repair_span': canonical_span.to_dict(),
        'minimal_span_length': int(legacy['h']),
        'repair_plan': legacy.get('repair_plan'),
        'num_search_calls': legacy.get('num_search_calls', 0),
        'attempt': legacy.get('attempt'),
    }


def _failure_span_from_start(start_step: int, span_length: int) -> ContiguousSpan:
    return ContiguousSpan(start_step=int(start_step), span_length=int(span_length))


def generate_dataset(
    *,
    train_count: int,
    eval_count: int,
    seed: int,
    max_span_length: int,
    failure_set: str = 'core',
) -> dict[str, list[dict[str, Any]]]:
    train = generate_examples(
        count=train_count,
        split='train',
        seed=seed,
        max_span_length=max_span_length,
        failure_set=failure_set,
    )
    eval_rows = generate_examples(
        count=eval_count,
        split='eval',
        seed=seed + 17,
        max_span_length=max_span_length,
        failure_set=failure_set,
    )
    return {'train': train, 'eval': eval_rows}


def save_dataset(
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    output_dir: str | Path,
) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_path = output / 'train.jsonl'
    eval_path = output / 'eval.jsonl'
    meta_path = output / 'dataset_summary.json'
    save_jsonl(train_path, train_rows)
    save_jsonl(eval_path, eval_rows)
    summary = summarize_dataset(train_rows, eval_rows)
    save_json(meta_path, summary)
    return {
        'train_jsonl': str(train_path),
        'eval_jsonl': str(eval_path),
        'summary_json': str(meta_path),
    }


def summarize_dataset(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    def split_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        span_counter = Counter(_oracle_repair_span(row).get('minimal_span_length') for row in rows)
        template_counter = Counter(row.get('failure_template') for row in rows)
        return {
            'num_examples': len(rows),
            'minimal_span_length_histogram': {
                str(key): value for key, value in sorted(span_counter.items(), key=lambda kv: str(kv[0]))
            },
            'minimal_span_gt1_fraction': sum(
                1 for row in rows if (_oracle_repair_span(row).get('minimal_span_length') or 0) > 1
            ) / max(len(rows), 1),
            'failure_templates': dict(template_counter),
        }

    return {'train': split_summary(train_rows), 'eval': split_summary(eval_rows)}


def train_retrieval_model(train_rows: list[dict[str, Any]]) -> RetrievalRepairModel:
    model = RetrievalRepairModel()
    model.fit(train_rows)
    return model


def save_model(model: RetrievalRepairModel, path: str | Path) -> None:
    save_json(path, model.to_dict())


def load_model(path: str | Path) -> RetrievalRepairModel:
    return RetrievalRepairModel.from_dict(load_json(path))


def evaluate_model(
    *,
    eval_rows: list[dict[str, Any]],
    model: RetrievalRepairModel,
    max_span_length: int = 4,
    top_k_starts: int = 5,
    top_k_predictions: int = 3,
    random_budget: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    rng = random.Random(seed)
    totals = Counter()
    by_template: dict[str, Counter] = defaultdict(Counter)
    details: list[dict[str, Any]] = []
    for row in eval_rows:
        template = str(row.get('failure_template'))
        oracle = _oracle_repair_span(row)
        oracle_span_length = oracle.get('minimal_span_length')
        oracle_failure_span = (
            ContiguousSpan.from_dict(oracle['minimal_failure_span'])
            if oracle.get('minimal_failure_span')
            else None
        )
        totals['examples'] += 1
        by_template[template]['examples'] += 1
        if oracle.get('recovered'):
            totals['oracle_recovered'] += 1
            by_template[template]['oracle_recovered'] += 1
        for span_budget in range(1, max_span_length + 1):
            if oracle_span_length is not None and oracle_span_length <= span_budget:
                totals[f'recoverable_at_{span_budget}'] += 1
                by_template[template][f'recoverable_at_{span_budget}'] += 1
        if oracle_span_length is not None and oracle_span_length > 1:
            totals['minimal_span_gt1'] += 1
            by_template[template]['minimal_span_gt1'] += 1

        span_len_1 = exhaustive_span_search(row, max_span_length=1)
        if span_len_1['recovered']:
            totals['span_length_1_recovered'] += 1
            by_template[template]['span_length_1_recovered'] += 1

        learned_oracle_start = learned_span_search(
            row,
            model,
            failure_span_starts=[oracle_failure_span.start_step] if oracle_failure_span else [],
            top_k_predictions=top_k_predictions,
        )
        if learned_oracle_start['recovered']:
            totals['learned_oracle_span_start_recovered'] += 1
            by_template[template]['learned_oracle_span_start_recovered'] += 1
        if learned_oracle_start.get('top1_exact_span'):
            totals['learned_top1_exact_span'] += 1
            by_template[template]['learned_top1_exact_span'] += 1

        ranked_starts = ranked_failure_span_starts(row, top_k=top_k_starts)
        if oracle_failure_span is not None and oracle_failure_span.start_step in ranked_starts[:1]:
            totals['failure_span_start_hit_at_1'] += 1
            by_template[template]['failure_span_start_hit_at_1'] += 1
        if oracle_failure_span is not None and oracle_failure_span.start_step in ranked_starts[:3]:
            totals['failure_span_start_hit_at_3'] += 1
            by_template[template]['failure_span_start_hit_at_3'] += 1
        if oracle_failure_span is not None and oracle_failure_span.start_step in ranked_starts[:top_k_starts]:
            totals['failure_span_start_hit_at_k'] += 1
            by_template[template]['failure_span_start_hit_at_k'] += 1

        learned_ranked = learned_span_search(
            row,
            model,
            failure_span_starts=ranked_starts,
            top_k_predictions=top_k_predictions,
        )
        if learned_ranked['recovered']:
            totals['ranked_span_recovered'] += 1
            by_template[template]['ranked_span_recovered'] += 1
        totals['ranked_span_search_calls'] += learned_ranked['search_calls']
        by_template[template]['ranked_span_search_calls'] += learned_ranked['search_calls']

        random_result = random_span_search(
            row,
            rng=rng,
            budget=random_budget,
            max_span_length=max_span_length,
        )
        if random_result['recovered']:
            totals['random_span_recovered'] += 1
            by_template[template]['random_span_recovered'] += 1

        details.append(
            {
                'example_id': row.get('example_id'),
                'failure_template': template,
                'oracle_span_length': oracle_span_length,
                'oracle_failure_span': oracle.get('minimal_failure_span'),
                'oracle_canonical_repair_span': oracle.get('canonical_repair_span'),
                'ranked_failure_span_starts': ranked_starts,
                'span_length_1_recovered': span_len_1['recovered'],
                'learned_oracle_span_start': learned_oracle_start,
                'ranked_span_search': learned_ranked,
                'random_span_recovered': random_result['recovered'],
            }
        )
    return {
        'summary': render_counters(totals, max_span_length=max_span_length),
        'by_template': {
            template: render_counters(counter, max_span_length=max_span_length)
            for template, counter in by_template.items()
        },
        'details': details,
    }


def render_counters(counter: Counter, *, max_span_length: int) -> dict[str, Any]:
    examples = max(counter.get('examples', 0), 1)
    payload: dict[str, Any] = {
        'examples': counter.get('examples', 0),
        'oracle_recoverability': counter.get('oracle_recovered', 0) / examples,
        'minimal_span_gt1_fraction': counter.get('minimal_span_gt1', 0) / examples,
        'span_length_1_recoverability': counter.get('span_length_1_recovered', 0) / examples,
        'learned_oracle_span_start_recoverability': counter.get('learned_oracle_span_start_recovered', 0) / examples,
        'learned_top1_exact_span': counter.get('learned_top1_exact_span', 0) / examples,
        'failure_span_start_hit_at_1': counter.get('failure_span_start_hit_at_1', 0) / examples,
        'failure_span_start_hit_at_3': counter.get('failure_span_start_hit_at_3', 0) / examples,
        'failure_span_start_hit_at_k': counter.get('failure_span_start_hit_at_k', 0) / examples,
        'ranked_span_recoverability': counter.get('ranked_span_recovered', 0) / examples,
        'ranked_span_avg_search_calls': counter.get('ranked_span_search_calls', 0) / examples,
        'random_span_recoverability': counter.get('random_span_recovered', 0) / examples,
    }
    for span_budget in range(1, max_span_length + 1):
        payload[f'recoverability_at_{span_budget}'] = counter.get(
            f'recoverable_at_{span_budget}',
            0,
        ) / examples
    return payload


def exhaustive_span_search(row: dict[str, Any], *, max_span_length: int) -> dict[str, Any]:
    task = DependentToolTask(**row['task'])
    failed_plan = plan_from_dicts(row['failed_plan'])
    correct_plan = plan_from_dicts(row['correct_plan'])
    calls = 0
    for span_length in range(1, max_span_length + 1):
        for failure_start_step in range(0, len(failed_plan) - span_length + 1):
            failure_span = _failure_span_from_start(failure_start_step, span_length)
            for repair_start_step in range(0, len(correct_plan) - span_length + 1):
                canonical_repair_span = _failure_span_from_start(repair_start_step, span_length)
                calls += 1
                attempt = verify_repair_span_substitution(
                    task=task,
                    failed_plan=failed_plan,
                    failure_span=failure_span,
                    canonical_repair_span=canonical_repair_span,
                    correct_plan=correct_plan,
                )
                if attempt['recovered']:
                    return {
                        'recovered': True,
                        'minimal_failure_span': failure_span.to_dict(),
                        'canonical_repair_span': canonical_repair_span.to_dict(),
                        'minimal_span_length': span_length,
                        'search_calls': calls,
                    }
    return {'recovered': False, 'search_calls': calls}


def learned_span_search(
    row: dict[str, Any],
    model: RetrievalRepairModel,
    *,
    failure_span_starts: list[int],
    top_k_predictions: int,
) -> dict[str, Any]:
    oracle = _oracle_repair_span(row)
    oracle_failure_span = (
        ContiguousSpan.from_dict(oracle['minimal_failure_span'])
        if oracle.get('minimal_failure_span')
        else None
    )
    oracle_canonical_repair_span = (
        ContiguousSpan.from_dict(oracle['canonical_repair_span'])
        if oracle.get('canonical_repair_span')
        else None
    )
    calls = 0
    top1_exact_span = False
    for failure_span_start in failure_span_starts:
        predictions = model.predict(row, failure_span_start, top_k=top_k_predictions)
        if predictions and oracle_failure_span is not None and oracle_canonical_repair_span is not None:
            first = predictions[0]
            top1_exact_span = top1_exact_span or (
                failure_span_start == oracle_failure_span.start_step
                and first.canonical_repair_span.start_step == oracle_canonical_repair_span.start_step
                and first.canonical_repair_span.span_length == oracle_canonical_repair_span.span_length
            )
        for prediction in predictions:
            calls += 1
            attempt = verify_span_prediction(row, failure_span_start, prediction)
            if attempt['recovered']:
                failure_span = _failure_span_from_start(
                    failure_span_start,
                    prediction.canonical_repair_span.span_length,
                )
                return {
                    'recovered': True,
                    'minimal_failure_span': failure_span.to_dict(),
                    'canonical_repair_span': prediction.canonical_repair_span.to_dict(),
                    'minimal_span_length': prediction.canonical_repair_span.span_length,
                    'search_calls': calls,
                    'top1_exact_span': top1_exact_span,
                }
    return {'recovered': False, 'search_calls': calls, 'top1_exact_span': top1_exact_span}


def verify_span_prediction(
    row: dict[str, Any],
    failure_span_start: int,
    label: RepairSpanLabel,
) -> dict[str, Any]:
    task = DependentToolTask(**row['task'])
    failed_plan = plan_from_dicts(row['failed_plan'])
    correct_plan = plan_from_dicts(row['correct_plan'])
    failure_span = _failure_span_from_start(
        failure_span_start,
        label.canonical_repair_span.span_length,
    )
    if failure_span.end_step >= len(failed_plan):
        return {'recovered': False}
    if label.canonical_repair_span.end_step >= len(correct_plan):
        return {'recovered': False}
    return verify_repair_span_substitution(
        task=task,
        failed_plan=failed_plan,
        failure_span=failure_span,
        canonical_repair_span=label.canonical_repair_span,
        correct_plan=correct_plan,
    )


def ranked_failure_span_starts(row: dict[str, Any], *, top_k: int) -> list[int]:
    return [int(candidate['step_id']) for candidate in rank_dependent_tool_starts(row, top_k=top_k)]


def random_span_search(
    row: dict[str, Any],
    *,
    rng: random.Random,
    budget: int,
    max_span_length: int,
) -> dict[str, Any]:
    failed_plan = plan_from_dicts(row['failed_plan'])
    correct_plan = plan_from_dicts(row['correct_plan'])
    for calls in range(1, budget + 1):
        span_length = rng.randint(1, max_span_length)
        failure_span_start = rng.randint(0, len(failed_plan) - span_length)
        canonical_repair_start = rng.randint(0, len(correct_plan) - span_length)
        attempt = verify_span_prediction(
            row,
            failure_span_start,
            RepairSpanLabel(
                canonical_repair_span=ContiguousSpan(
                    start_step=canonical_repair_start,
                    span_length=span_length,
                )
            ),
        )
        if attempt['recovered']:
            return {
                'recovered': True,
                'minimal_failure_span': _failure_span_from_start(
                    failure_span_start,
                    span_length,
                ).to_dict(),
                'canonical_repair_span': ContiguousSpan(
                    start_step=canonical_repair_start,
                    span_length=span_length,
                ).to_dict(),
                'minimal_span_length': span_length,
                'search_calls': calls,
            }
    return {'recovered': False, 'search_calls': budget}


def load_dataset(train_jsonl: str | Path, eval_jsonl: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return load_jsonl(train_jsonl), load_jsonl(eval_jsonl)
