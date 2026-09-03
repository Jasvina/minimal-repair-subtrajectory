from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from VRSO.formal_experiments.runtime.io.save_utils import load_jsonl, save_json, save_jsonl
from VRSO.formal_experiments.runtime.search.minimal_repair_search import (
    build_repair_summary,
    load_or_build_candidate_span_starts,
    run_tau2_minimal_repair_search,
)
from VRSO.formal_experiments.runtime.search.repair_generator import (
    DEFAULT_API_BASE_URL,
    DEFAULT_REPAIR_MODEL,
    LLMRepairBackend,
    StaticRepairBackend,
)
from VRSO.formal_experiments.runtime.search.search_config import SearchConfig, load_search_config


def _litellm_base_url_from_chat_url(url: str | None) -> str | None:
    if not url:
        return None
    cleaned = url.rstrip('/')
    return cleaned[: -len('/chat')] if cleaned.endswith('/chat') else cleaned


def _apply_litellm_connection_args(
    current_args: dict,
    *,
    api_key: str | None,
    base_url: str | None,
) -> dict:
    updated = dict(current_args)
    if api_key:
        updated['api_key'] = api_key
    normalized_base_url = _litellm_base_url_from_chat_url(base_url)
    if normalized_base_url:
        updated['base_url'] = normalized_base_url
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run tau2 minimal recoverable subtrajectory search with real branch replay and official evaluation.'
    )
    parser.add_argument('--input-jsonl', required=True, help='Normalized failed trajectories JSONL.')
    parser.add_argument('--results-json', required=True, help='Official tau2 results.json path.')
    parser.add_argument('--output-jsonl', required=True, help='Per-trajectory repair search results.')
    parser.add_argument('--attempts-jsonl', help='Optional per-attempt detailed results.')
    parser.add_argument('--candidate-span-starts-jsonl', '--candidate-starts-jsonl', dest='candidate_span_starts_jsonl', help='Read/write candidate span starts JSONL.')
    parser.add_argument('--summary-json', help='Optional summary JSON output.')
    parser.add_argument(
        '--tau2-repo-dir',
        default='./tau2-bench',
        help='Path to the official tau2-bench repository.',
    )
    parser.add_argument(
        '--search-config',
        default=str(Path(__file__).resolve().parents[1] / 'configs' / 'search.yaml'),
    )
    parser.add_argument('--max-span-length', '--hmax', dest='max_span_length', type=int, help='Override max span length from search config.')
    parser.add_argument('--beam-width', type=int, help='Override beam width from search config.')
    parser.add_argument('--limit', type=int, help='Only run the first N failed trajectories.')
    parser.add_argument(
        '--repair-backend',
        choices=['llm', 'static'],
        default='llm',
    )
    parser.add_argument('--repair-model', default=DEFAULT_REPAIR_MODEL)
    parser.add_argument('--repair-base-url', default=DEFAULT_API_BASE_URL)
    parser.add_argument('--repair-api-key')
    parser.add_argument('--timeout-seconds', type=int, default=600)
    parser.add_argument(
        '--continuation-mode',
        choices=['strict_replay', 'agent_continue'],
        default='strict_replay',
        help='strict_replay reuses the original suffix; agent_continue hands control back to tau2 agent+user LLMs.',
    )
    parser.add_argument('--agent-llm', help='Override tau2 continuation agent model, e.g. openai/deepseek-v3.2.')
    parser.add_argument('--user-llm', help='Override tau2 continuation user model, e.g. openai/deepseek-v3.2.')
    parser.add_argument('--agent-api-key', help='API key for the tau2 continuation agent LLM.')
    parser.add_argument('--user-api-key', help='API key for the tau2 continuation user LLM.')
    parser.add_argument(
        '--agent-base-url',
        help='OpenAI-compatible base URL for the tau2 continuation agent LLM. If a /chat endpoint is provided, it is normalized to the parent /v1 URL for LiteLLM.',
    )
    parser.add_argument(
        '--user-base-url',
        help='OpenAI-compatible base URL for the tau2 continuation user LLM. If a /chat endpoint is provided, it is normalized to the parent /v1 URL for LiteLLM.',
    )
    args = parser.parse_args()

    repair_api_key = (
        args.repair_api_key
        or os.getenv('VRSO_REPAIR_API_KEY')
        or os.getenv('OPENAI_API_KEY')
        or os.getenv('AIHUB_API_KEY')
    )

    tau2_repo_dir = Path(args.tau2_repo_dir).expanduser().resolve()
    tau2_src_dir = tau2_repo_dir / 'src'
    if str(tau2_src_dir) not in sys.path:
        sys.path.insert(0, str(tau2_src_dir))

    try:
        search_config = load_search_config(args.search_config)
    except RuntimeError:
        search_config = SearchConfig()
    if args.max_span_length is not None:
        search_config.max_span_length_main = args.max_span_length
    if args.beam_width is not None:
        search_config.beam_width = args.beam_width

    if args.repair_backend == 'static':
        backend = StaticRepairBackend()
    else:
        if not repair_api_key:
            raise RuntimeError(
                'No repair API key found. Pass --repair-api-key or set VRSO_REPAIR_API_KEY.'
            )
        backend = LLMRepairBackend(
            api_key=repair_api_key,
            model=args.repair_model,
            base_url=args.repair_base_url,
        )

    trajectories = load_jsonl(args.input_jsonl)
    if args.limit is not None:
        trajectories = trajectories[: args.limit]

    candidate_path = Path(args.candidate_span_starts_jsonl) if args.candidate_span_starts_jsonl else None
    candidate_rows = load_or_build_candidate_span_starts(
        candidate_path=candidate_path,
        trajectories=trajectories,
        config=search_config,
    )
    if args.agent_llm:
        base_agent_args = _apply_litellm_connection_args(
            {},
            api_key=args.agent_api_key or repair_api_key,
            base_url=args.agent_base_url or args.repair_base_url,
        )
    else:
        base_agent_args = None
    if args.user_llm:
        base_user_args = _apply_litellm_connection_args(
            {},
            api_key=args.user_api_key or repair_api_key,
            base_url=args.user_base_url or args.repair_base_url,
        )
    else:
        base_user_args = None

    artifacts = run_tau2_minimal_repair_search(
        trajectories=trajectories,
        candidate_rows=candidate_rows,
        results_json=args.results_json,
        tau2_repo_dir=tau2_repo_dir,
        search_config=search_config,
        repair_backend=backend,
        timeout_seconds=args.timeout_seconds,
        continuation_mode=args.continuation_mode,
        agent_llm=args.agent_llm,
        user_llm=args.user_llm,
        agent_llm_args=base_agent_args,
        user_llm_args=base_user_args,
    )

    save_jsonl(args.output_jsonl, artifacts.trajectory_results)
    if args.attempts_jsonl:
        save_jsonl(args.attempts_jsonl, artifacts.attempt_results)
    if args.summary_json:
        save_json(args.summary_json, build_repair_summary(artifacts.trajectory_results))


if __name__ == '__main__':
    main()
