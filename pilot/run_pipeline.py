# -*- coding: utf-8 -*-
"""
第7步: on-policy 总控 runner —— 串起完整 chunk 循环
每 chunk: 教师打标 -> 师生筛选 S -> 教师续训(v+1) -> 学生蒸馏 -> chunk 即时评测
跨环境编排: 教师步骤用 base env, 学生步骤用 opfd env (openprompt 1.0.1 依赖)

用法 (任意 env, 纯 stdlib):
  python pilot/run_pipeline.py --chunks 0 1 2 3
  python pilot/run_pipeline.py --chunks 0 1 2 3 --overwrite   # 忽略已有产物重跑
"""
import os
import csv
import sys
import argparse
import subprocess
import time
from datetime import datetime
from pathlib import Path

from run_dirs import results_run_dir, output_run_dir, ckpts_run_dir

ROOT = Path(__file__).resolve().parents[1]
RESULTS = results_run_dir()
PY_TEACHER = sys.executable
PY_STUDENT = os.environ.get("PY_STUDENT", sys.executable)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--py_teacher", default=PY_TEACHER)
    p.add_argument("--py_student", default=PY_STUDENT)
    p.add_argument("--gpu_teacher", default="0")
    p.add_argument("--gpu_student", default="0")
    p.add_argument("--init_student_ckpt", default=f"{ckpts_run_dir()}/student_init_seed108.ckpt")
    p.add_argument("--seed", type=int, default=None, help="当前seed (记录进summary, 由run_seeds传入)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def run(cmd, desc):
    print(f"\n>>> {desc}\n>>> {' '.join(cmd)}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"{desc} 失败 (exit {r.returncode})")
    print(f"<<< {desc} 完成 ({time.time()-t0:.1f}s)", flush=True)


def exists(path):
    return os.path.exists(path)


def macro_metrics(y_true, y_pred):
    """纯 stdlib macro Acc/Pre/Rec/F1 (二类 0/1)"""
    n = len(y_true)
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / n
    stats = {}
    for cls in (0, 1):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        pre = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
        stats[cls] = (pre, rec, f1)
    pre = sum(stats[c][0] for c in stats) / 2
    rec = sum(stats[c][1] for c in stats) / 2
    f1 = sum(stats[c][2] for c in stats) / 2
    return acc, pre, rec, f1


def main():
    args = parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    # 对齐 autoautorun: 每个 run 开始清空累积评测文件
    with open(f"{RESULTS}/label_for_cal.csv", "w", newline="") as f:
        csv.writer(f).writerow(["true_label", "pred_label"])
    metrics_path = f"{RESULTS}/per_chunk_metrics.csv"
    with open(metrics_path, "w", newline="") as f:
        csv.writer(f).writerow(["chunk", "acc", "pre", "rec", "f1", "eval_sec"])

    program_start = time.time()
    cur_student = args.init_student_ckpt
    chunk_times = {}

    for c in args.chunks:
        print(f"\n{'='*20} CHUNK {c} 开始 {'='*20}", flush=True)
        t_chunk = time.time()
        v = c  # chunk c 由 Teacher-v c 打标 (v0 打 chunk0, v1 打 chunk1, ...)
        teacher_v = v + 1

        softlabel_csv = f"{RESULTS}/chunk{c}_teacher_v{v}_softlabel.csv"
        if not exists(softlabel_csv) or args.overwrite:
            run([args.py_teacher, "pilot/teacher_softlabel.py", "--chunk", str(c),
                 "--model_version", str(v), "--gpu", args.gpu_teacher],
                f"chunk{c} step1: Teacher-v{v} 打 soft label")
        else:
            print(f"skip step1 (已存在 {softlabel_csv})")

        s_csv = f"{RESULTS}/chunk{c}_S{c + 1}.csv"
        if not exists(s_csv) or args.overwrite:
            skip_cal = [] if c == 0 else ["--skip_calibration"]  # c>0 的学生是蒸馏产物(无calibration)
            run([args.py_student, "pilot/build_S.py", "--chunk", str(c),
                 "--teacher_version", str(v), "--student_ckpt", cur_student,
                 "--gpu", args.gpu_student] + skip_cal,
                f"chunk{c} step2: 师生一致性筛选 -> S")
        else:
            print(f"skip step2 (已存在 {s_csv})")

        run([args.py_teacher, "pilot/finetune_lora_continue.py", "--from_version", str(v),
             "--chunk", str(c), "--gpu", args.gpu_teacher],
            f"chunk{c} step3: 教师续训 v{v} -> v{teacher_v}")

        new_student = f"{ckpts_run_dir()}/student_chunk{c}_v{v}.ckpt"
        if not exists(new_student) or args.overwrite:
            run([args.py_student, "pilot/student_distill.py", "--chunk", str(c),
                 "--teacher_version", str(v), "--init_ckpt", cur_student,
                 "--out_ckpt", new_student, "--gpu", args.gpu_student],
                f"chunk{c} step4: 学生软标签蒸馏 (回放池)")
        else:
            print(f"skip step4 (已存在 {new_student})")

        run([args.py_student, "pilot/eval_chunk.py", "--chunk", str(c),
             "--student_ckpt", new_student, "--gpu", args.gpu_student],
            f"chunk{c} step5: chunk 内即时评测")

        cur_student = new_student
        chunk_times[c] = time.time() - t_chunk
        print(f"{'='*20} CHUNK {c} 完成 ({chunk_times[c]:.1f}s) {'='*20}", flush=True)

    # 汇总: 总体指标 + 每 chunk 耗时 (对齐 autoautorun 口径)
    rows = list(csv.reader(open(f"{RESULTS}/label_for_cal.csv", encoding="utf-8")))[1:]
    y_true = [int(r[0]) for r in rows]
    y_pred = [int(r[1]) for r in rows]
    overall = macro_metrics(y_true, y_pred)

    per_chunk = list(csv.reader(open(metrics_path, encoding="utf-8")))[1:]
    pipeline_sec = time.time() - program_start

    # init 成本 (步骤1教师微调 + 步骤2学生初始训练), 若已落盘则读入
    import json
    init_teacher = init_student = None
    try:
        with open(f"{output_run_dir()}/init_cost_teacher.json", encoding="utf-8") as f:
            init_teacher = json.load(f).get("wall_sec")
    except OSError:
        pass
    try:
        with open(f"{ckpts_run_dir()}/init_cost_student.json", encoding="utf-8") as f:
            init_student = json.load(f).get("wall_sec")
    except OSError:
        pass

    lines = [
        "=" * 20,
        f"on-policy pipeline run @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"chunks: {args.chunks}",
    ]
    if args.seed is not None:
        lines.append(f"seed: {args.seed}")
    lines += [
        "-" * 20,
        *[f"chunk {r[0]}: Acc={r[1]} Pre={r[2]} Rec={r[3]} F1={r[4]} eval={r[5]}s "
          f"wall={chunk_times.get(int(r[0]), 0):.1f}s" for r in per_chunk],
        "-" * 20,
        f"Overall: Acc={overall[0]:.4f} Pre={overall[1]:.4f} Rec={overall[2]:.4f} F1={overall[3]:.4f}",
        f"NumSamples: {len(rows)}",
        f"PipelineSec: {pipeline_sec:.2f}",
    ]
    if init_teacher is not None:
        lines.append(f"InitTeacherSec: {init_teacher}")
    if init_student is not None:
        lines.append(f"InitStudentSec: {init_student}")
    if init_teacher is not None and init_student is not None:
        lines.append(f"TotalWithInitSec: {pipeline_sec + init_teacher + init_student:.2f}")
    lines += ["=" * 20]
    summary = "\n".join(lines) + "\n"
    print(summary, flush=True)
    with open(f"{RESULTS}/pipeline_summary.txt", "a") as f:
        f.write(summary)


if __name__ == "__main__":
    main()
