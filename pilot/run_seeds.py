# -*- coding: utf-8 -*-
"""
多种子实验总控 (独立于 run_pipeline.py, 不修改现有脚本)
- 每个 seed 完整跑: 教师初始微调 -> 学生初始训练 -> on-policy pipeline (--overwrite)
- chunks 默认按目标域数据总量自动切满 (chunk_size=800, 向上取整), 覆盖全部数据
- 模型产物逐 seed 覆盖 (教师v0~vk、学生ckpt 同路径覆盖, 不占额外磁盘)
- 指标逐 seed 追加到 results/<源域-目标域>/seed_results.csv (+ 逐chunk明细 seed_chunk_metrics.csv)
- --report 可对已跑的指定 seed 取均值±标准差

用法:
  python pilot/run_seeds.py --seeds 42 108 188 2024 7        # 跑5个seed
  python pilot/run_seeds.py --report 42 188 2024             # 对选定3个seed取平均
"""
import os
import csv
import re
import json
import sys
import argparse
import subprocess
import time
from datetime import datetime
from pathlib import Path

from run_dirs import results_run_dir, TARGET_CSV

ROOT = Path(__file__).resolve().parents[1]
CHUNK_SIZE = 800
RESULTS = results_run_dir()
PY_TEACHER = sys.executable
PY_STUDENT = os.environ.get("PY_STUDENT", sys.executable)
SUMMARY_TXT = f"{RESULTS}/pipeline_summary.txt"


def default_chunks():
    """按目标域数据总量自动切满: 800/chunk, 向上取整"""
    import math
    n = 0
    with open(TARGET_CSV, "r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 4 and row[2].strip():
                n += 1
    return list(range(math.ceil(n / CHUNK_SIZE)))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[1117])
    p.add_argument("--chunks", type=int, nargs="+", default=None,
                   help="默认按目标域总量自动切满 (800/chunk)")
    p.add_argument("--report", type=int, nargs="+", default=None, help="仅对指定seed求均值, 不跑实验")
    p.add_argument("--start_step", type=int, default=1, choices=[1, 2, 3],
                   help="从第几步开始 (步骤失败后续跑: 2=跳过教师微调, 3=跳过前两步)")
    p.add_argument("--gpu", default="0")
    return p.parse_args()


def run(cmd, desc):
    print(f"\n>>> {desc}\n>>> {' '.join(cmd)}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"{desc} 失败 (exit {r.returncode})")
    print(f"<<< {desc} 完成 ({time.time()-t0:.1f}s)", flush=True)


def parse_last_summary():
    """解析 pipeline_summary.txt 最后一个 run 块"""
    with open(SUMMARY_TXT, encoding="utf-8") as f:
        blocks = [b for b in f.read().split("====================") if b.strip()]
    block = blocks[-1]
    out = {"chunks": {}, "overall": {}, "timings": {}}
    for line in block.strip().splitlines():
        m = re.match(r"chunk (\d+): Acc=([\d.]+) Pre=([\d.]+) Rec=([\d.]+) F1=([\d.]+)", line)
        if m:
            out["chunks"][int(m.group(1))] = tuple(float(m.group(i)) for i in range(2, 6))
        m = re.match(r"Overall: Acc=([\d.]+) Pre=([\d.]+) Rec=([\d.]+) F1=([\d.]+)", line)
        if m:
            out["overall"] = {"acc": float(m.group(1)), "pre": float(m.group(2)),
                              "rec": float(m.group(3)), "f1": float(m.group(4))}
        for key in ("PipelineSec", "InitTeacherSec", "InitStudentSec", "TotalWithInitSec"):
            m = re.match(rf"{key}: ([\d.]+)", line)
            if m:
                out["timings"][key] = float(m.group(1))
    return out


def save_seed_result(seed, wall_sec, parsed):
    ov = parsed["overall"]
    t = parsed["timings"]
    row = {
        "seed": seed,
        "overall_acc": f"{ov['acc']:.4f}", "overall_pre": f"{ov['pre']:.4f}",
        "overall_rec": f"{ov['rec']:.4f}", "overall_f1": f"{ov['f1']:.4f}",
        "pipeline_sec": t.get("PipelineSec", ""),
        "init_teacher_sec": t.get("InitTeacherSec", ""),
        "init_student_sec": t.get("InitStudentSec", ""),
        "total_with_init_sec": t.get("TotalWithInitSec", ""),
        "wall_sec": round(wall_sec, 1),
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    path = f"{RESULTS}/seed_results.csv"
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)

    cpath = f"{RESULTS}/seed_chunk_metrics.csv"
    cexists = os.path.exists(cpath)
    with open(cpath, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not cexists:
            w.writerow(["seed", "chunk", "acc", "pre", "rec", "f1"])
        for c, (acc, pre, rec, f1) in sorted(parsed["chunks"].items()):
            w.writerow([seed, c, acc, pre, rec, f1])
    return row


def print_table(rows):
    print(f"\n{'seed':>6} {'Acc':>8} {'Pre':>8} {'Rec':>8} {'F1':>8} {'总时长(s)':>10}")
    print("-" * 52)
    for r in sorted(rows, key=lambda r: -float(r["overall_f1"])):
        print(f"{r['seed']:>6} {r['overall_acc']:>8} {r['overall_pre']:>8} "
              f"{r['overall_rec']:>8} {r['overall_f1']:>8} {r['total_with_init_sec'] or r['wall_sec']:>10}")


def load_rows():
    path = f"{RESULTS}/seed_results.csv"
    if not os.path.exists(path):
        return []
    return list(csv.DictReader(open(path, encoding="utf-8")))


def do_report(seeds):
    rows = [r for r in load_rows() if int(r["seed"]) in seeds]
    if not rows:
        print("seed_results.csv 中没有这些 seed 的记录")
        return
    picked = [r for r in rows if int(r["seed"]) in seeds][-len(seeds):]
    n = len(picked)
    keys = ["overall_acc", "overall_pre", "overall_rec", "overall_f1"]
    means = {k: sum(float(r[k]) for r in picked) / n for k in keys}
    stds = {k: (sum((float(r[k]) - means[k]) ** 2 for r in picked) / (n - 1)) ** 0.5 if n > 1 else 0.0
            for k in keys}
    print(f"\n=== {n} 个 seed 平均 (seeds={sorted(seeds)}) ===")
    for k in keys:
        print(f"{k}: {means[k]:.4f} ± {stds[k]:.4f}")


def do_run(seeds, chunks, gpu, start_step=1):
    for seed in seeds:
        print(f"\n{'#'*20} SEED {seed} 开始 {datetime.now().strftime('%H:%M:%S')} {'#'*20}", flush=True)
        t0 = time.time()
        if start_step <= 1:
            run([PY_TEACHER, "pilot/finetune_lora.py", "--seed", str(seed), "--gpu", gpu],
                f"seed{seed} step1: 教师初始LoRA微调")
        if start_step <= 2:
            run([PY_STUDENT, "pilot/student_prompt.py", "--mode", "train_init",
                 "--seed", str(seed), "--gpu", gpu],
                f"seed{seed} step2: 学生初始few-shot训练")
        run([PY_TEACHER, "pilot/run_pipeline.py", "--chunks", *[str(c) for c in chunks],
             "--seed", str(seed), "--overwrite"],
            f"seed{seed} step3: on-policy pipeline")
        wall = time.time() - t0
        parsed = parse_last_summary()
        row = save_seed_result(seed, wall, parsed)
        print(f"\n{'#'*20} SEED {seed} 完成 (wall {wall:.0f}s) {'#'*20}", flush=True)
        print_table(load_rows())

    # 最后一次汇总前, 把本run最后一个seed的init成本json标记为已用 (pipeline summary 已含 TotalWithInitSec)
    print(f"\n全部 seed 完成 @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def main():
    args = parse_args()
    if args.report:
        do_report(args.report)
    else:
        chunks = args.chunks if args.chunks is not None else default_chunks()
        print(f"chunks: {chunks[0]}..{chunks[-1]} (共{len(chunks)}个, 自动切满)", flush=True)
        do_run(args.seeds, chunks, args.gpu, args.start_step)


if __name__ == "__main__":
    main()
