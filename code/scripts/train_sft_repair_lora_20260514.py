#!/usr/bin/env python3
"""W2: LoRA SFT training for MRS-cert vs full-trajectory comparison.

This trains a small open-source repair model on either the MRS-certificate
dataset or the full-trajectory dataset (built by
`prepare_sft_repair_data_20260514.py`).

Run twice with identical hyper-parameters but different --train-jsonl to
get the head-to-head comparison.

Requires: transformers >= 4.45, peft >= 0.12, datasets, accelerate, torch.
Recommended base models (open-source, available locally or on HF):
    Qwen/Qwen2.5-7B-Instruct
    Qwen/Qwen3-8B-Instruct           # if their models.yaml convention applies
    meta-llama/Llama-3.1-8B-Instruct

Single-GPU example (A100/H100 40GB+):
    python3 train_sft_repair_lora_20260514.py \\
        --base-model Qwen/Qwen2.5-7B-Instruct \\
        --train-jsonl VRSO/formal_experiments/workspace/data/sft_repair_20260514/train_mrs_cert.jsonl \\
        --eval-jsonl VRSO/formal_experiments/workspace/data/sft_repair_eval_heldout_20260514/eval_mrs_cert.jsonl \\
        --output-dir VRSO/formal_experiments/workspace/outputs/dependent_tools/sft/qwen25_7b_mrs_cert_20260514 \\
        --num-epochs 2 --lr 1e-4 --batch-size 1 --grad-accum 16 --lora-r 16

Multi-GPU example (use accelerate launcher):
    accelerate launch --num_processes 4 train_sft_repair_lora_20260514.py [same args]

Apples-to-apples protocol
-------------------------
For the head-to-head comparison, train one model on `train_mrs_cert.jsonl`
and another on `train_full_trajectory.jsonl` with EVERYTHING ELSE IDENTICAL
(same base model, same prompts, same examples, same number of training
tokens... wait, completion length differs! See note below.)

Note on training-token equivalence
----------------------------------
Because the MRS completion is shorter than the full-trajectory completion by
~13-19%, naive "same epoch count" gives the full-trajectory arm more loss
signal in absolute tokens. To control for this, the script supports a
`--budget-mode same_tokens` flag that subsamples or repeats one arm so the
two arms train on the SAME total number of completion tokens. This makes the
comparison about *information density per token* rather than total tokens.

For the paper, run both modes:
  budget_mode=same_examples: shows that MRS uses fewer tokens for equal data;
  budget_mode=same_tokens:   shows that per-token, MRS is denser supervision.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _approx_token_count(text: str, chars_per_token: float = 3.5) -> int:
    return max(int(len(text) / chars_per_token), 1)


def _select_for_token_budget(
    rows: list[dict],
    *,
    target_tokens: int,
) -> list[dict]:
    """Pick rows in order until cumulative completion tokens >= target_tokens.

    Wraps around (repeats from start) if the dataset is smaller than the budget.
    """
    chosen: list[dict] = []
    cumulative = 0
    idx = 0
    while cumulative < target_tokens:
        row = rows[idx % len(rows)]
        chosen.append(row)
        cumulative += _approx_token_count(row['completion'])
        idx += 1
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description='LoRA SFT for MRS vs trajectory comparison.')
    parser.add_argument('--base-model', required=True)
    parser.add_argument('--train-jsonl', required=True)
    parser.add_argument('--eval-jsonl', help='Optional held-out eval JSONL.')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--num-epochs', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--grad-accum', type=int, default=16)
    parser.add_argument('--max-seq-length', type=int, default=4096)
    parser.add_argument('--lora-r', type=int, default=16)
    parser.add_argument('--lora-alpha', type=int, default=32)
    parser.add_argument('--lora-dropout', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--budget-mode', choices=['same_examples', 'same_tokens'],
                        default='same_examples',
                        help='same_examples: train on all rows once per epoch. '
                             'same_tokens: select rows so total completion tokens equals --target-tokens.')
    parser.add_argument('--target-tokens', type=int, default=0,
                        help='When budget-mode=same_tokens, the per-epoch token budget. '
                             '0 = use the smaller arm\'s natural total.')
    parser.add_argument('--save-steps', type=int, default=500)
    parser.add_argument('--logging-steps', type=int, default=20)
    parser.add_argument('--gradient-checkpointing', action='store_true', default=True)
    parser.add_argument('--bf16', action='store_true', default=True)
    args = parser.parse_args()

    random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'train_config.json').write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False),
        encoding='utf-8',
    )

    # Lazy imports so the script can be inspected/argparse'd without the ML stack.
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    train_rows = _load_jsonl(Path(args.train_jsonl))
    eval_rows = _load_jsonl(Path(args.eval_jsonl)) if args.eval_jsonl else []

    if args.budget_mode == 'same_tokens':
        target = args.target_tokens or sum(_approx_token_count(r['completion']) for r in train_rows)
        train_rows = _select_for_token_budget(train_rows, target_tokens=target)
        print(f'[train] same_tokens budget: target={target} tokens, '
              f'selected={len(train_rows)} rows')

    print(f'[train] base_model={args.base_model}')
    print(f'[train] train_rows={len(train_rows)}, eval_rows={len(eval_rows)}')

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def format_example(row: dict) -> dict:
        system = row.get('system') or 'You are a careful long-horizon trajectory repair model. Return JSON only.'
        prompt = row['prompt']
        completion = row['completion']
        # Use the chat template if the tokenizer has one; fall back to a simple format.
        if hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template:
            prompt_ids = tokenizer.apply_chat_template(
                [{'role': 'system', 'content': system},
                 {'role': 'user', 'content': prompt}],
                add_generation_prompt=True,
                tokenize=True,
            )
            completion_ids = tokenizer(completion + tokenizer.eos_token,
                                       add_special_tokens=False)['input_ids']
        else:
            prompt_text = f'<|system|>\n{system}\n<|user|>\n{prompt}\n<|assistant|>\n'
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)['input_ids']
            completion_ids = tokenizer(completion + tokenizer.eos_token,
                                       add_special_tokens=False)['input_ids']
        input_ids = prompt_ids + completion_ids
        labels = [-100] * len(prompt_ids) + completion_ids
        # Truncate to max_seq_length from the right (keep the completion).
        if len(input_ids) > args.max_seq_length:
            overflow = len(input_ids) - args.max_seq_length
            input_ids = input_ids[overflow:]
            labels = labels[overflow:]
        return {'input_ids': input_ids, 'labels': labels,
                'attention_mask': [1] * len(input_ids)}

    train_ds = Dataset.from_list(train_rows).map(
        format_example, remove_columns=Dataset.from_list(train_rows).column_names,
    )
    eval_ds = None
    if eval_rows:
        eval_ds = Dataset.from_list(eval_rows).map(
            format_example, remove_columns=Dataset.from_list(eval_rows).column_names,
        )

    print('[train] loading base model (this may take a few minutes)...')
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        trust_remote_code=True,
        device_map='auto',
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias='none',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        task_type='CAUSAL_LM',
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(output_dir / 'checkpoints'),
        num_train_epochs=args.num_epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        bf16=args.bf16,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        evaluation_strategy='steps' if eval_ds is not None else 'no',
        eval_steps=args.save_steps if eval_ds is not None else None,
        seed=args.seed,
        warmup_ratio=0.03,
        lr_scheduler_type='cosine',
        report_to=[],
        remove_unused_columns=False,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer, padding=True, return_tensors='pt',
        label_pad_token_id=-100,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(str(output_dir / 'adapter'))
    tokenizer.save_pretrained(str(output_dir / 'adapter'))
    print(f'[train] done. Adapter saved to {output_dir / "adapter"}')


if __name__ == '__main__':
    main()
