# -*- coding: utf-8 -*-
"""
教师大模型对目标域数据打 soft label
- 按文件原始顺序切 chunk (chunk_size=800)
- soft label: 对 "0"/"1" 两个 token 的 logits 做 softmax -> P(1)
- 输入 prompt 与微调 finetune_lora.py 中 PROMPT_TEMPLATE 完全一致

用法:
  python pilot/teacher_softlabel.py --chunk 0          # chunk1
  python pilot/teacher_softlabel.py --chunk 0 1        # chunk1+chunk2
  python pilot/teacher_softlabel.py --model_version 1  # 用 Teacher-v1 的 adapter
"""
import os
import csv
import argparse

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from run_dirs import results_run_dir, output_run_dir, QWEN_MODEL_PATH, TARGET_CSV

# ---------------- 路径配置 ----------------
BASE_MODEL_PATH = QWEN_MODEL_PATH
ADAPTER_V0 = f"{output_run_dir()}/qwen25-7b-lora/final"
TEACHER_VDIR = f"{output_run_dir()}/teacher_v{{v}}"  # v>=1 的续训 adapter

CHUNK_SIZE = 800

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

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--chunk", type=int, nargs="+", required=True, help="要打标的 chunk 序号, 从0开始")
    p.add_argument("--model_version", type=int, default=0, help="教师版本: 0=初始LoRA, 1=v1续训...")
    p.add_argument("--base_model", default=BASE_MODEL_PATH)
    p.add_argument("--gpu", type=str, default="1")
    p.add_argument("--batch_size", type=int, default=16)
    return p.parse_args()


def load_all_rows(csv_path):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 4:
                continue
            rows.append(row)
    return rows


def get_chunk(rows, chunk_id):
    start = chunk_id * CHUNK_SIZE
    return rows[start:start + CHUNK_SIZE]


def load_teacher(version, base_model, gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa",
    )
    if version == 0:
        adapter = ADAPTER_V0
    else:
        adapter = TEACHER_VDIR.format(v=version) + "/final"
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    model.to("cuda")
    print(f"[teacher] loaded v{version} adapter from {adapter}")
    return tokenizer, model


@torch.no_grad()
def compute_p1(tokenizer, model, samples, batch_size):
    """对每条样本返回 P(1): 在最后一个位置上取 '0'/'1' 两个token的logits做softmax"""
    id0 = tokenizer.encode("0", add_special_tokens=False)
    id1 = tokenizer.encode("1", add_special_tokens=False)
    assert len(id0) == 1 and len(id1) == 1, "0/1 不是单token"
    id0, id1 = id0[0], id1[0]

    results = []
    for i in range(0, len(samples), batch_size):
        batch = samples[i:i + batch_size]
        prompts = [PROMPT_TEMPLATE.format(category=c, text=t) for c, t, _ in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                        max_length=256, padding_side="left").to("cuda")
        logits = model(**enc).logits[:, -1, :]  # 最后一个位置
        two = torch.stack([logits[:, id0], logits[:, id1]], dim=-1).float()
        probs = torch.softmax(two, dim=-1)
        p1 = probs[:, 1].tolist()
        results.extend(p1)
        if (i // batch_size) % 10 == 0:
            print(f"  [softlabel] {i + len(batch)}/{len(samples)}", flush=True)
    return results


def main():
    args = parse_args()
    all_rows = load_all_rows(TARGET_CSV)
    print(f"[data] total {len(all_rows)} rows, chunk_size={CHUNK_SIZE}")

    tokenizer, model = load_teacher(args.model_version, args.base_model, args.gpu)

    output_dir = results_run_dir()
    for chunk_id in args.chunk:
        chunk_rows = get_chunk(all_rows, chunk_id)
        samples = [(row[1].strip(), row[2].strip(), row[3].strip()) for row in chunk_rows]
        print(f"[chunk{chunk_id}] {len(chunk_rows)} rows, computing soft labels...")
        p1_list = compute_p1(tokenizer, model, samples, args.batch_size)

        out_path = os.path.join(output_dir, f"chunk{chunk_id}_teacher_v{args.model_version}_softlabel.csv")
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sample_id", "category", "text", "true_label", "teacher_p1", "teacher_pred"])
            for row, p1 in zip(chunk_rows, p1_list):
                pred = "1" if p1 >= 0.5 else "0"
                writer.writerow([row[0], row[1], row[2], row[3], f"{p1:.6f}", pred])
        print(f"[done] saved {out_path}")


if __name__ == "__main__":
    main()
