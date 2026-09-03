#!/usr/bin/env python3
"""W2 eval: Evaluate an SFT-trained LoRA repair adapter on held-out failures.

Loads a base model + LoRA adapter, runs greedy generation on each held-out
failed trajectory, and scores the generated repair JSON with the same
`_evaluate_repair` used elsewhere in VRSO.

The output schema mirrors `fewshot_repair_summary.json` so the same
downstream analysis / figure scripts can ingest it.

Usage (single GPU):
    python3 eval_sft_repair_20260514.py \\
        --base-model Qwen/Qwen2.5-7B-Instruct \\
        --adapter-dir VRSO/formal_experiments/workspace/outputs/dependent_tools/sft/qwen25_7b_mrs_cert_20260514/adapter \\
        --eval-jsonl VRSO/formal_experiments/workspace/data/sft_repair_eval_heldout_20260514/eval_mrs_cert.jsonl \\
        --output-dir VRSO/formal_experiments/workspace/outputs/dependent_tools/sft/qwen25_7b_mrs_cert_20260514/eval

The --eval-jsonl can be EITHER the MRS or full-trajectory eval file: only
the `prompt` and `metadata` fields are used; the `completion` field is the
GOLD and is ignored at inference time.

The trained adapter's quality is measured by: did it RECOVER the failed task
according to the controlled verifier? (Not whether it matches the gold
completion verbatim.)

For the head-to-head comparison, run this script TWICE:
  - once with --adapter-dir pointing at the MRS-trained adapter
  - once with --adapter-dir pointing at the full-trajectory-trained adapter
Use the SAME --eval-jsonl for both. Compare the resulting
`sft_repair_eval_summary.json` files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from VRSO.formal_experiments.benchmarks.dependent_tools.runner import generate_dataset  # noqa: E402
from VRSO.formal_experiments.scripts.run_dependent_tool_llm_repair_baseline import (  # noqa: E402
    _evaluate_repair,
    _parse_json_object,
)


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _reload_original_row(meta: dict[str, Any], failure_set: str, max_span_length: int,
                         _cache: dict[tuple[int, str, int], list[dict]] = {}) -> dict[str, Any]:
    """The SFT JSONL strips the original 'row' (with failed_plan etc) into
    a prompt string. To re-score with `_evaluate_repair`, we regenerate the
    underlying dependent_tools row by seed+row_index lookup. This is
    deterministic because the dataset generator is seed-controlled.
    """
    seed = int(meta['seed'])
    key = (seed, failure_set, max_span_length)
    if key not in _cache:
        ds = generate_dataset(
            seed=seed, train_count=max(meta.get('row_index', 0) + 1, 0) if 'train' in meta.get('demo_style', '') else 0,
            eval_count=max(meta.get('row_index', 0) + 1, 0),
            failure_set=failure_set, max_span_length=max_span_length,
        )
        # Default: regenerate large enough split to cover all row indices.
        _cache[key] = ds['eval'] if ds.get('eval') else ds['train']
    rows = _cache[key]
    idx = int(meta['row_index'])
    # Find by row_index in case ordering doesn't match.
    for r in rows:
        if int(r.get('row_index', -1)) == idx:
            return r
    # Fallback: index directly (most common case).
    return rows[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description='Eval SFT LoRA repair adapter.')
    parser.add_argument('--base-model', required=True)
    parser.add_argument('--adapter-dir', required=True,
                        help='Path to the LoRA adapter directory; if None, use base model only.')
    parser.add_argument('--eval-jsonl', required=True,
                        help='Held-out eval JSONL (only prompt/metadata are used).')
    parser.add_argument('--failure-set', default='extended')
    parser.add_argument('--max-span-length', type=int, default=4)
    parser.add_argument('--max-new-tokens', type=int, default=1024)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--max-rows', type=int, default=0, help='0 = all.')
    parser.add_argument('--bf16', action='store_true', default=True)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f'[eval] loading base model: {args.base_model}')
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        trust_remote_code=True,
        device_map='auto',
    )
    if args.adapter_dir and args.adapter_dir.lower() not in ('none', 'null', ''):
        print(f'[eval] applying adapter: {args.adapter_dir}')
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    rows = _load_jsonl(Path(args.eval_jsonl))
    if args.max_rows > 0:
        rows = rows[: args.max_rows]
    print(f'[eval] eval rows = {len(rows)}')

    details: list[dict[str, Any]] = []
    started = time.time()
    for i, sft_row in enumerate(rows):
        meta = sft_row['metadata']
        system = sft_row.get('system') or 'You are a careful long-horizon trajectory repair model. Return JSON only.'
        prompt = sft_row['prompt']

        if hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template:
            input_ids = tokenizer.apply_chat_template(
                [{'role': 'system', 'content': system},
                 {'role': 'user', 'content': prompt}],
                add_generation_prompt=True,
                return_tensors='pt',
            ).to(model.device)
        else:
            prompt_text = f'<|system|>\n{system}\n<|user|>\n{prompt}\n<|assistant|>\n'
            input_ids = tokenizer(prompt_text, return_tensors='pt', add_special_tokens=False).input_ids.to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        completion_ids = output_ids[0][input_ids.shape[1]:]
        completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True)

        # Score with the controlled verifier
        try:
            proposal = _parse_json_object(completion_text)
            original_row = _reload_original_row(meta, args.failure_set, args.max_span_length)
            evaluation = _evaluate_repair(original_row, proposal, max_span_length=args.max_span_length)
            recovered = bool(evaluation.get('success'))
            success_delete_length = int(evaluation.get('delete_length') or 0) if recovered else None
            error = None
        except Exception as exc:
            evaluation = None
            recovered = False
            success_delete_length = None
            error = str(exc)

        # Was the chosen span exactly the oracle minimal?
        oracle_minimal = meta.get('oracle_minimal_span_length')
        exact_oracle = bool(recovered and success_delete_length == oracle_minimal)

        details.append({
            'seed': meta.get('seed'),
            'row_index': meta.get('row_index'),
            'example_id': meta.get('example_id'),
            'failure_template': meta.get('failure_template'),
            'oracle_minimal_span_length': oracle_minimal,
            'recovered': recovered,
            'success_delete_length': success_delete_length,
            'exact_oracle_span_success': exact_oracle,
            'completion_text_chars': len(completion_text),
            'error': error,
        })

        if (i + 1) % 20 == 0:
            elapsed = time.time() - started
            print(f'[eval] {i + 1}/{len(rows)} done in {elapsed:.0f}s '
                  f'(recovered so far: {sum(1 for d in details if d["recovered"])}/{len(details)})')

    elapsed = time.time() - started
    total = len(details)
    recovered = sum(1 for d in details if d['recovered'])
    exact_oracle = sum(1 for d in details if d['exact_oracle_span_success'])
    errors = sum(1 for d in details if d['error'])

    summary = {
        'base_model': args.base_model,
        'adapter_dir': args.adapter_dir,
        'eval_jsonl': args.eval_jsonl,
        'examples_total': total,
        'recovered_total': recovered,
        'recoverability': recovered / max(total, 1),
        'exact_oracle_span_success_total': exact_oracle,
        'exact_oracle_span_success_rate': exact_oracle / max(total, 1),
        'errors_total': errors,
        'wall_clock_seconds': elapsed,
    }
    (output_dir / 'sft_repair_eval_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8',
    )
    (output_dir / 'sft_repair_eval_details.jsonl').write_text(
        '\n'.join(json.dumps(d, ensure_ascii=False) for d in details) + '\n',
        encoding='utf-8',
    )
    print(f'[eval] done: {recovered}/{total} = {recovered/max(total,1):.1%}, '
          f'exact={exact_oracle}/{total}, errors={errors}, '
          f'wall_clock={elapsed:.0f}s')


if __name__ == '__main__':
    main()
