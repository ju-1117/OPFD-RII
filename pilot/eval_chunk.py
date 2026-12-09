# -*- coding: utf-8 -*-
"""
第6步: chunk 内即时评测 —— 当前学生在当前 chunk 上的 Acc/Pre/Rec/F1
- 追加 true_label, pred_label 到 results/label_for_cal.csv (autoautorun 口径)
- 追加 (chunk, 指标, 耗时) 到 results/per_chunk_metrics.csv
- 注意: 恒评蒸馏后的学生 -> 不带 calibration

用法 (opfd env):
  python pilot/eval_chunk.py --chunk 0 --student_ckpt <ckpt>
"""
import os
import csv
import time
import argparse

import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import student_prompt as sp
from run_dirs import results_run_dir, TARGET_CSV

CHUNK_SIZE = 800


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--chunk", type=int, required=True)
    p.add_argument("--student_ckpt", required=True)
    p.add_argument("--seed", type=int, default=108)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--gpu", type=str, default="0")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    sp.set_seed(args.seed)

    class A:
        template_id = 0
        seed = args.seed
    model, tokenizer, WrapperClass = sp.build_model(A)
    model.load_state_dict(torch.load(args.student_ckpt, map_location="cuda"))

    examples = sp.RecommendProcessor().get_examples_by_path(TARGET_CSV)
    examples = examples[args.chunk * CHUNK_SIZE:(args.chunk + 1) * CHUNK_SIZE]
    loader = sp.make_loader(model, tokenizer, WrapperClass, examples, args.batch_size)

    t0 = time.time()
    labels, _, preds = sp.predict_soft(model, loader)
    eval_sec = time.time() - t0

    acc = accuracy_score(labels, preds)
    pre = precision_score(labels, preds, average="macro", zero_division=0)
    rec = recall_score(labels, preds, average="macro", zero_division=0)
    f1 = f1_score(labels, preds, average="macro", zero_division=0)
    print(f"[chunk{args.chunk}] Acc={acc:.4f} Pre={pre:.4f} Rec={rec:.4f} F1={f1:.4f} ({eval_sec:.1f}s)")

    results_dir = results_run_dir()
    with open(f"{results_dir}/label_for_cal.csv", "a", newline="") as f:
        csv.writer(f).writerows(zip(labels, preds))
    metrics_path = f"{results_dir}/per_chunk_metrics.csv"
    if not os.path.exists(metrics_path):
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(["chunk", "acc", "pre", "rec", "f1", "eval_sec"])
    with open(metrics_path, "a", newline="") as f:
        csv.writer(f).writerow([args.chunk, f"{acc:.4f}", f"{pre:.4f}", f"{rec:.4f}", f"{f1:.4f}", f"{eval_sec:.1f}"])


if __name__ == "__main__":
    main()
