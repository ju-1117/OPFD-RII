# -*- coding: utf-8 -*-
"""
第4步: 教师续训 (on-policy 核心) —— S_chunk 微调更新教师 LoRA
- 复用并继续训练同一个 LoRA adapter (不新建)
- 数据: replay_pool.csv 中指定 chunk 的 S (consistent + corrected, 已过滤低置信)
- 目标: hard_label (教师 argmax) 标准 CE; 输入 prompt 与 finetune_lora.py 完全一致
- 超参: 1 epoch, lr 1e-5 (初始 1e-4 的 1/10), cosine, batch 2 x accum 8

用法:
  python pilot/finetune_lora_continue.py --from_version 0 --chunk 0   # v0 -> v1, 用 chunk0 的 S
  python pilot/finetune_lora_continue.py --from_version 1 --chunk 1   # v1 -> v2
"""
import os
import csv
import json
import argparse

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import PeftModel

from run_dirs import results_run_dir, output_run_dir, QWEN_MODEL_PATH

BASE_MODEL_PATH = QWEN_MODEL_PATH
ADAPTER_V0 = f"{output_run_dir()}/qwen25-7b-lora/final"
TEACHER_VDIR = f"{output_run_dir()}/teacher_v{{v}}"
REPLAY_POOL = f"{results_run_dir()}/replay_pool.csv"
OUTPUT_ROOT = output_run_dir()

PROMPT_ZH = (
    "你是一个弹幕相关性判断助手。请判断下面的弹幕文本是否与直播带货商品相关。\n"
    "类别：{category}\n"
    "弹幕：{text}\n"
    "如果弹幕与商品相关（询问、购买意向、对商品的评价等）输出 1，否则输出 0。\n"
    "只输出一个数字。"
)
PROMPT_EN = (
    "You are an assistant for determining whether a livestream comment is related to the promoted product.\n"
    "Category: {category}\n"
    "Comment: {text}\n"
    "If the comment is related to the product, including questions, purchase intent, or product evaluations, output 1; otherwise output 0.\n"
    "Output only one digit."
)
PROMPT_TEMPLATE = (
    PROMPT_EN if os.environ.get("TASK_LANG", "zh").lower() == "en" else PROMPT_ZH
)


RESPONSE = {"0": "0", "1": "1"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--from_version", type=int, required=True, help="续训起始教师版本 (-> from_version+1)")
    p.add_argument("--chunk", type=int, required=True, help="使用哪个 chunk 的 S 数据")
    p.add_argument("--base_model", default=BASE_MODEL_PATH)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=1117)
    p.add_argument("--gpu", type=str, default="0")
    return p.parse_args()


def load_S_from_pool(chunk_id):
    """读 replay_pool.csv 中该 chunk 的高质量子集 S"""
    rows = []
    with open(REPLAY_POOL, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = {name: i for i, name in enumerate(header)}
        for row in reader:
            if int(row[idx["chunk"]]) == chunk_id:
                rows.append((row[idx["category"]], row[idx["text"]], row[idx["hard_label"]]))
    print(f"[data] S from chunk{chunk_id}: {len(rows)} rows")
    assert rows, "replay_pool 中没有该 chunk 的数据, 请先运行 build_S.py"
    return rows


class ContinualDataset(Dataset):
    def __init__(self, samples, tokenizer, max_len):
        self.data = []
        for category, text, label in samples:
            prompt = PROMPT_TEMPLATE.format(category=category, text=text)
            response = RESPONSE[label]
            full_ids = tokenizer(prompt + response, truncation=True, max_length=max_len)["input_ids"]
            prompt_ids = tokenizer(prompt, truncation=True, max_length=max_len)["input_ids"]
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
            self.data.append({"input_ids": full_ids, "labels": labels})

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    torch.manual_seed(args.seed)

    new_version = args.from_version + 1
    output_dir = TEACHER_VDIR.format(v=new_version)
    if args.from_version == 0:
        adapter_dir = ADAPTER_V0
    else:
        adapter_dir = TEACHER_VDIR.format(v=args.from_version) + "/final"
    print(f"[teacher] {adapter_dir} -> {output_dir} (data: chunk{args.chunk} S)")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    samples = load_S_from_pool(args.chunk)
    train_dataset = ContinualDataset(samples, tokenizer, args.max_len)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=os.path.join(output_dir, "tmp_trainer"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        save_strategy="no",
        bf16=True,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True),
    )
    trainer.train()

    final_dir = os.path.join(output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    with open(os.path.join(output_dir, "continue_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    print(f"[done] Teacher-v{new_version} saved to: {final_dir}")


if __name__ == "__main__":
    main()
