# -*- coding: utf-8 -*-
"""
第3步: 师生一致性筛选 -> 生成 S_chunk + replay_pool + 统计报告
- 一致(argmax相同且|ΔP|<0.3): 保留, 标签=教师
- 不一致: 修正为教师标签保留
- 教师低置信 P(1)∈[0.4,0.6): 过滤, 不进 S
- 报告: 保留/修正/过滤统计 + |ΔP|分布 + 教师/学生/修正后 vs 真值 Acc/F1 (真值仅诊断)

用法:
  python pilot/build_S.py --chunk 0                # 教师 v0 + 初始学生
  python pilot/build_S.py --chunk 1 --teacher_version 1
"""
import os
import csv
import argparse

import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import student_prompt as sp
from run_dirs import results_run_dir, ckpts_run_dir, TARGET_CSV

CHUNK_SIZE = 800

# 筛选阈值 (可配置, 供后续调参)
CONF_LOW, CONF_HIGH = 0.4, 0.6
DP_THRESHOLD = 0.3


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--chunk", type=int, required=True)
    p.add_argument("--teacher_version", type=int, default=0)
    p.add_argument("--student_ckpt", default=f"{ckpts_run_dir()}/student_init_seed108.ckpt")
    p.add_argument("--skip_calibration", action="store_true",
                   help="蒸馏学生ckpt不含calibration, 推理时也须关闭")
    p.add_argument("--seed", type=int, default=1117)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--gpu", type=str, default="0")
    return p.parse_args()


def read_chunk_rows(chunk_id):
    rows = []
    with open(TARGET_CSV, "r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 5:
                rows.append(row)
    return rows[chunk_id * CHUNK_SIZE:(chunk_id + 1) * CHUNK_SIZE]


def read_teacher_softlabel(chunk_id, version):
    path = f"{results_run_dir()}/chunk{chunk_id}_teacher_v{version}_softlabel.csv"
    p1_list = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header[4] == "teacher_p1"
        for row in reader:
            p1_list.append(float(row[4]))
    print(f"[teacher] {len(p1_list)} soft labels from {path}")
    return p1_list


class Args:
    template_id = 0
    seed = 108
    batch_size = 16


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # 1. 数据 + 教师 soft label
    chunk_rows = read_chunk_rows(args.chunk)
    teacher_p1 = read_teacher_softlabel(args.chunk, args.teacher_version)
    assert len(chunk_rows) == len(teacher_p1), "chunk行数与教师softlabel数量不一致"

    # 2. 学生 soft label (calibration 用相同 seed 重算, 与训练一致)
    sp.set_seed(args.seed)
    model, tokenizer, WrapperClass = sp.build_model(Args)
    model.load_state_dict(torch.load(args.student_ckpt, map_location="cuda"))
    if not args.skip_calibration:
        train_all = sp.load_examples(sp.TRAIN_CSV, with_label=True)
        sp.apply_calibration(model, tokenizer, WrapperClass, train_all, Args)

    examples = sp.RecommendProcessor().get_examples_by_path(TARGET_CSV)
    examples = examples[args.chunk * CHUNK_SIZE:(args.chunk + 1) * CHUNK_SIZE]
    loader = sp.make_loader(model, tokenizer, WrapperClass, examples, args.batch_size)
    _, student_p1, student_preds = sp.predict_soft(model, loader)

    # 3. 逐条对比筛选
    s_rows, stats = [], {"consistent": 0, "corrected": 0, "filtered": 0}
    dp_hist = {"0-0.05": 0, "0.05-0.1": 0, "0.1-0.2": 0, "0.2-0.3": 0, "0.3-0.5": 0, "0.5-1.0": 0}

    def dp_bin(dp):
        if dp < 0.05: return "0-0.05"
        if dp < 0.1: return "0.05-0.1"
        if dp < 0.2: return "0.1-0.2"
        if dp < 0.3: return "0.2-0.3"
        if dp < 0.5: return "0.3-0.5"
        return "0.5-1.0"

    t_labels = [1 if p >= 0.5 else 0 for p in teacher_p1]
    for row, tp, spp in zip(chunk_rows, teacher_p1, student_p1):
        dp = abs(tp - spp)
        dp_hist[dp_bin(dp)] += 1
        t_pred = 1 if tp >= 0.5 else 0
        s_pred = 1 if spp >= 0.5 else 0
        if CONF_LOW <= tp < CONF_HIGH:
            stats["filtered"] += 1
            continue
        flag = "consistent" if (t_pred == s_pred and dp < DP_THRESHOLD) else "corrected"
        stats[flag] += 1
        s_rows.append([row[0], row[1], row[2], row[4], t_pred, f"{tp:.6f}", f"{spp:.6f}", flag])

    # 4. 写 S + replay_pool (按 chunk 去重后追加)
    results_dir = results_run_dir()
    s_path = f"{results_dir}/chunk{args.chunk}_S{args.chunk + 1}.csv"
    with open(s_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "category", "text", "reasoning", "hard_label",
                    "teacher_p1", "student_p1", "flag"])
        w.writerows(s_rows)

    pool_path = f"{results_dir}/replay_pool.csv"
    header = ["chunk", "teacher_version", "sample_id", "category", "text", "reasoning",
              "hard_label", "teacher_p1", "student_p1", "flag"]
    old_rows = []
    if os.path.exists(pool_path):
        with open(pool_path, "r", encoding="utf-8") as f:
            r = csv.reader(f)
            next(r, None)
            old_rows = [r0 for r0 in r if int(r0[0]) != args.chunk]
    with open(pool_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(old_rows)
        for r0 in s_rows:
            w.writerow([args.chunk, args.teacher_version] + r0)

    # 5. 统计报告 (真值仅诊断)
    true_labels = [int(r[3]) for r in chunk_rows]
    s_hard = [int(r[4]) for r in s_rows]
    s_true = [t for t, tp in zip(true_labels, teacher_p1) if not (CONF_LOW <= tp < CONF_HIGH)]

    def metrics(y, yhat):
        return (accuracy_score(y, yhat), precision_score(y, yhat, average="macro", zero_division=0),
                recall_score(y, yhat, average="macro", zero_division=0),
                f1_score(y, yhat, average="macro", zero_division=0))

    t_m = metrics(true_labels, t_labels)
    s_m = metrics(true_labels, student_preds)
    s1_m = metrics(s_true, s_hard) if s_true else (0, 0, 0, 0)
    n = len(chunk_rows)

    report = f"""# Chunk {args.chunk} 师生一致性筛选报告 (teacher v{args.teacher_version})

## 筛选统计 (总数 {n})
- consistent (argmax一致 且 |ΔP|<{DP_THRESHOLD}): {stats['consistent']} ({stats['consistent']/n:.1%})
- corrected (不一致, 修正为教师标签): {stats['corrected']} ({stats['corrected']/n:.1%})
- filtered (教师低置信 P∈[{CONF_LOW},{CONF_HIGH})): {stats['filtered']} ({stats['filtered']/n:.1%})
- S 大小: {len(s_rows)}

## argmax 不一致率
- {sum(1 for tp, spp in zip(teacher_p1, student_p1) if (tp >= 0.5) != (spp >= 0.5)) / n:.1%}

## |ΔP| 分布 (教师 vs 学生)
""" + "\n".join(f"- {k}: {v} ({v/n:.1%})" for k, v in dp_hist.items()) + f"""

## 诊断 (真值仅用于报告, 不参与筛选)
- 教师 vs 真值:    Acc={t_m[0]:.4f} Pre={t_m[1]:.4f} Rec={t_m[2]:.4f} F1={t_m[3]:.4f}
- 学生 vs 真值:    Acc={s_m[0]:.4f} Pre={s_m[1]:.4f} Rec={s_m[2]:.4f} F1={s_m[3]:.4f}
- S(修正后) vs 真值: Acc={s1_m[0]:.4f} Pre={s1_m[1]:.4f} Rec={s1_m[2]:.4f} F1={s1_m[3]:.4f}
"""
    report_path = f"{results_dir}/chunk{args.chunk}_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"[done] S -> {s_path}\n       pool -> {pool_path}\n       report -> {report_path}")


if __name__ == "__main__":
    main()
