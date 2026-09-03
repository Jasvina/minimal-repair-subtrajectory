from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from VRSO.formal_experiments.benchmarks.dependent_tools.runner import (
    evaluate_model,
    generate_dataset,
    save_dataset,
    save_model,
    train_retrieval_model,
)
from VRSO.formal_experiments.runtime.io.save_utils import save_json
from VRSO.formal_experiments.runtime.search.search_config import load_yaml_config


def mean_std(values: list[float]) -> dict[str, float]:
    if not values:
        return {'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0}
    return {
        'mean': statistics.fmean(values),
        'std': statistics.stdev(values) if len(values) > 1 else 0.0,
        'min': min(values),
        'max': max(values),
    }


def main() -> None:
    default_config_path = Path(__file__).resolve().parents[1] / 'configs' / 'benchmarks.yaml'
    parser = argparse.ArgumentParser(description='Run dependent-tools minimal-span feasibility across multiple seeds.')
    parser.add_argument('--run-name', default='multiseed_run')
    parser.add_argument('--benchmark-config', default=str(default_config_path))
    parser.add_argument('--seeds', default='3,7,11,13,17')
    parser.add_argument('--train-count', type=int)
    parser.add_argument('--eval-count', type=int)
    parser.add_argument('--max-span-length', '--hmax', dest='max_span_length', type=int)
    parser.add_argument('--failure-set')
    parser.add_argument('--top-k-starts', type=int, default=5)
    parser.add_argument('--top-k-predictions', type=int, default=3)
    parser.add_argument('--random-budget', type=int, default=5)
    parser.add_argument(
        '--data-root',
        default=str(
            Path(__file__).resolve().parents[1]
            / 'workspace'
            / 'data'
            / 'dependent_tools'
            / 'runs'
        ),
    )
    parser.add_argument(
        '--output-root',
        default=str(
            Path(__file__).resolve().parents[1]
            / 'workspace'
            / 'outputs'
            / 'dependent_tools'
            / 'runs'
        ),
    )
    args = parser.parse_args()

    benchmark_cfg = load_yaml_config(args.benchmark_config)
    dependent_cfg = dict(benchmark_cfg.get('dependent_tools') or {})
    train_count = args.train_count or int(dependent_cfg.get('train_examples', 512))
    eval_count = args.eval_count or int(dependent_cfg.get('eval_examples', 256))
    max_span_length = args.max_span_length or int(dependent_cfg.get('max_span_length', dependent_cfg.get('hmax', 4)))
    failure_set = args.failure_set or str(dependent_cfg.get('failure_set', 'core'))
    seeds = [int(item.strip()) for item in args.seeds.split(',') if item.strip()]

    run_root = Path(args.output_root) / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []

    for seed in seeds:
        seed_name = f'seed_{seed}'
        data_dir = Path(args.data_root) / args.run_name / seed_name
        output_dir = run_root / seed_name
        output_dir.mkdir(parents=True, exist_ok=True)

        dataset = generate_dataset(
            train_count=train_count,
            eval_count=eval_count,
            seed=seed,
            max_span_length=max_span_length,
            failure_set=failure_set,
        )
        dataset_paths = save_dataset(
            train_rows=dataset['train'],
            eval_rows=dataset['eval'],
            output_dir=data_dir,
        )
        model = train_retrieval_model(dataset['train'])
        model_path = output_dir / 'retrieval_model.json'
        save_model(model, model_path)
        summary = evaluate_model(
            eval_rows=dataset['eval'],
            model=model,
            max_span_length=max_span_length,
            top_k_starts=args.top_k_starts,
            top_k_predictions=args.top_k_predictions,
            random_budget=args.random_budget,
            seed=seed,
        )
        summary_path = output_dir / 'feasibility_summary.json'
        save_json(summary_path, summary)
        summaries.append(
            {
                'seed': seed,
                'dataset_paths': dataset_paths,
                'model_json': str(model_path),
                'summary_json': str(summary_path),
                'overall': summary['summary'],
            }
        )

    metrics = [
        'oracle_recoverability',
        'minimal_span_gt1_fraction',
        'span_length_1_recoverability',
        'learned_oracle_span_start_recoverability',
        'learned_top1_exact_span',
        'failure_span_start_hit_at_1',
        'failure_span_start_hit_at_3',
        'failure_span_start_hit_at_k',
        'ranked_span_recoverability',
        'ranked_span_avg_search_calls',
        'random_span_recoverability',
    ]
    for span_budget in range(1, max_span_length + 1):
        metrics.append(f'recoverability_at_{span_budget}')
    aggregate = {
        metric: mean_std([float(item['overall'][metric]) for item in summaries]) for metric in metrics
    }
    payload = {
        'run_name': args.run_name,
        'seeds': seeds,
        'train_count': train_count,
        'eval_count': eval_count,
        'max_span_length': max_span_length,
        'failure_set': failure_set,
        'per_seed': summaries,
        'aggregate': aggregate,
    }
    aggregate_path = run_root / 'aggregate_summary.json'
    save_json(aggregate_path, payload)
    print({'aggregate_summary_json': str(aggregate_path), 'aggregate': aggregate})


if __name__ == '__main__':
    main()
