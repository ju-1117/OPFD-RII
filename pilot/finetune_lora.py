# -*- coding: utf-8 -*-
"""
LoRA 微调教师大模型（弹幕相关性二分类）
训练集: datasets/TextClassification/rec-dy/train.csv
  无表头, 每行: sample_id, 类别, 弹幕文本, 标签(0/1), 理由
均衡采样: 类别1样本与类别0样本数量取 min(两类数量) 各采样一半, 保证 1:1

用法:
  python pilot/finetune_lora.py                  # 默认参数
  python pilot/finetune_lora.py --epochs 3 --gpu 0
"""
import os
import csv
import json
import time
import random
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
from peft import LoraConfig, get_peft_model, TaskType

from run_dirs import output_run_dir, SOURCE_CSV, QWEN_MODEL_PATH

# ---------------- 默认路径配置 ----------------
MODEL_PATH = QWEN_MODEL_PATH
TRAIN_CSV = str(SOURCE_CSV)
OUTPUT_DIR = f"{output_run_dir()}/qwen25-7b-lora"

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

RESPONSE_1 = "1"
RESPONSE_0 = "0"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default=MODEL_PATH)
    p.add_argument("--train_csv", default=TRAIN_CSV)
    p.add_argument("--output_dir", default=OUTPUT_DIR)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--seed", type=int, default=1117)
    p.add_argument("--gpu", type=str, default="0")
    return p.parse_args()


def load_balanced_samples(csv_path, seed):
    """读取csv并做1:1均衡采样, 返回 [(category, text, label), ...]"""
    pos, neg = [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 4:
                continue
            category, text, label = row[1].strip(), row[2].strip(), row[3].strip()
            if label not in ("0", "1") or not text:
                continue
            (pos if label == "1" else neg).append((category, text, label))

    n = min(len(pos), len(neg))
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    samples = pos[:n] + neg[:n]
    rng.shuffle(samples)
    print(f"[data] label=1: {len(pos)}  label=0: {len(neg)}  -> balanced: {n}+{n} = {len(samples)}")
    return samples


class LoRADataset(Dataset):
    def __init__(self, samples, tokenizer, max_len):
        self.data = []
        for category, text, label in samples:
            prompt = PROMPT_TEMPLATE.format(category=category, text=text)
            response = RESPONSE_1 if label == "1" else RESPONSE_0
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
    t_start = time.time()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    samples = load_balanced_samples(args.train_csv, args.seed)
    train_dataset = LoRADataset(samples, tokenizer, args.max_len)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        save_strategy="epoch",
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

    final_dir = os.path.join(args.output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    with open(os.path.join(args.output_dir, "train_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    # 记录 init 成本, 供 run_pipeline 汇总
    wall_sec = time.time() - t_start
    train_runtime = getattr(trainer.state, "last_train_runtime", None) or \
        next((h.get("train_runtime") for h in reversed(trainer.state.log_history) if "train_runtime" in h), None)
    with open(os.path.join(output_run_dir(), "init_cost_teacher.json"), "w", encoding="utf-8") as f:
        json.dump({"train_runtime_sec": round(train_runtime or 0, 1), "wall_sec": round(wall_sec, 1)}, f)
    print(f"[done] LoRA adapter saved to: {final_dir} (wall {wall_sec:.1f}s)")


if __name__ == "__main__":
    main()
