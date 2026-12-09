# -*- coding: utf-8 -*-
"""主实验(pilot/, 本方法)结果汇总

数据源(只读, 不改任何实验产物):
  results/<pair>/seed_results.csv         每次 seed 的 overall 四指标 + 计时
  results/<pair>/pipeline_summary.txt     每次 run 的逐 chunk 指标(用于学习曲线)

输出:
  results/main_results_table.csv          论文用 ×100 表
  results/main_results_summary.md         主表 + 缺格清单 + 逐chunk + 计时
"""
import csv, os, re, statistics as st
from collections import OrderedDict
from pathlib import Path

RESULTS = str(Path(__file__).resolve().parent / "results")
PAIRS = ["生鲜水果-美食饮料", "美食饮料-生鲜水果", "服饰鞋履-珠宝首饰", "健康养生-服饰鞋履",
         "珠宝首饰-生活日杂", "生鲜水果-健康养生",
         "Apparel & Footwear-Toy & Handicraft", "Toy & Handicraft-Apparel & Footwear"]
TID = {p: f"T{i+1}" for i, p in enumerate(PAIRS)}
METRICS = [("acc", "Acc"), ("pre", "Pre"), ("rec", "Rec"), ("f1", "F1")]
TARGET_SEEDS = {"42", "108", "188"}

CHUNK_RE = re.compile(r"^chunk (\d+): Acc=([\d.]+) Pre=([\d.]+) Rec=([\d.]+) F1=([\d.]+)")
OVERALL_RE = re.compile(r"^Overall: Acc=([\d.]+) Pre=([\d.]+) Rec=([\d.]+) F1=([\d.]+)")
SEED_RE = re.compile(r"^seed: (\S+)")


def parse_blocks(pair):
    path = os.path.join(RESULTS, pair, "pipeline_summary.txt")
    if not os.path.isfile(path):
        return []
    blocks = [b for b in open(path, encoding="utf-8").read().split("=" * 20) if b.strip()]
    out = []
    for b in blocks:
        rec = {"seed": None, "chunks": {}, "overall": None}
        for line in b.strip().splitlines():
            m = SEED_RE.match(line)
            if m:
                rec["seed"] = m.group(1)
            m = CHUNK_RE.match(line)
            if m:
                rec["chunks"][int(m.group(1))] = tuple(float(m.group(i)) for i in range(2, 6))
            m = OVERALL_RE.match(line)
            if m:
                rec["overall"] = tuple(float(m.group(i)) for i in range(1, 5))
        if rec["overall"]:
            out.append(rec)
    return out


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


def fms(m, s):
    if m is None:
        return "—"
    return f"{m*100:.2f}±{s*100:.2f}"


rows, chunk_curves, extra_blocks = [], {}, 0
for pair in PAIRS:
    with open(os.path.join(RESULTS, pair, "seed_results.csv"), encoding="utf-8") as f:
        seeds = list(csv.DictReader(f))
    rec = {"task": TID[pair], "pair": pair, "n": len(seeds),
           "seeds": [r["seed"] for r in seeds],
           "n_samples": None, "chunks": None,
           "time_total": [float(r["total_with_init_sec"]) for r in seeds],
           "time_pipeline": [float(r["pipeline_sec"]) for r in seeds],
           "time_init": [float(r["init_teacher_sec"]) for r in seeds]}
    for k, _ in METRICS:
        vals = [float(r[f"overall_{k}"]) for r in seeds]
        rec[f"{k}_mean"], rec[f"{k}_std"] = ms(vals)
        rec[f"{k}_min"], rec[f"{k}_max"] = min(vals), max(vals)
    rec["per_seed"] = {r["seed"]: {k: float(r[f"overall_{k}"]) for k, _ in METRICS} for r in seeds}

    # 逐 chunk: 用 pipeline_summary 里的 run 块; 无 seed 标签的块按 overall 四元组匹配回 seed
    blocks = parse_blocks(pair)
    by_seed = {}
    for b in blocks:
        s = b["seed"]
        if s is None:
            for r in seeds:
                if all(abs(b["overall"][i] - float(r[f"overall_{k}"])) < 1e-4
                       for i, (k, _) in enumerate(METRICS)):
                    s = r["seed"]
                    break
        if s is None:
            extra_blocks += 1
            continue
        if b["chunks"]:
            by_seed[s] = b["chunks"]
    rec["chunk_seeds"] = sorted(by_seed)
    rec["candidates"] = []
    for b in blocks:
        if b["seed"] and b["seed"] not in rec["seeds"] and b["overall"]:
            rec["candidates"].append({
                "seed": b["seed"],
                "acc": b["overall"][0], "pre": b["overall"][1],
                "rec": b["overall"][2], "f1": b["overall"][3]})
    n_chunk = max((len(c) for c in by_seed.values()), default=0)
    rec["chunks"] = n_chunk
    curve = []
    for ci in range(n_chunk):
        accs = [c[ci][0] for c in by_seed.values() if ci in c]
        f1s = [c[ci][3] for c in by_seed.values() if ci in c]
        curve.append((ci, ms(accs), ms(f1s)))
    chunk_curves[pair] = curve
    rows.append(rec)

# 样本数 / chunk 数来自 summary 的 NumSamples
for rec in rows:
    path = os.path.join(RESULTS, rec["pair"], "pipeline_summary.txt")
    m = re.findall(r"^NumSamples: (\d+)", open(path, encoding="utf-8").read(), re.M)
    if m:
        rec["n_samples"] = int(m[-1])
    m = re.findall(r"^chunks: \[([\d, ]+)\]", open(path, encoding="utf-8").read(), re.M)
    if m:
        rec["chunks"] = len(m[-1].split(","))

macro = {}
for k, _ in METRICS:
    per_task_means = [r[f"{k}_mean"] for r in rows]
    macro[k] = st.mean(per_task_means)
full_seed_tasks = [r for r in rows if r["n"] >= 3]
macro3 = {k: st.mean(r[f"{k}_mean"] for r in full_seed_tasks) for k, _ in METRICS}
# 跨 seed 的宏平均(仅 3 seed 齐的任务, 按 seed 对齐)
common_seeds = set.intersection(*[set(r["seeds"]) for r in full_seed_tasks]) if full_seed_tasks else set()

# ---------- CSV ----------
with open(os.path.join(RESULTS, "main_results_table.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["task", "pair", "n_seeds", "seeds", "n_samples", "chunks",
                "ACC", "Precision", "Recall", "F1", "TotalTime_h"])
    for r in rows:
        w.writerow([r["task"], r["pair"], r["n"], " ".join(r["seeds"]), r["n_samples"], r["chunks"],
                    fms(r["acc_mean"], r["acc_std"]), fms(r["pre_mean"], r["pre_std"]),
                    fms(r["rec_mean"], r["rec_std"]), fms(r["f1_mean"], r["f1_std"]),
                    f"{st.mean(r['time_total'])/3600:.2f}"])
    w.writerow(["AVG", "8任务均值(按任务等权)", "", "", "", "",
                f"{macro['acc']*100:.2f}", f"{macro['pre']*100:.2f}",
                f"{macro['rec']*100:.2f}", f"{macro['f1']*100:.2f}", ""])

# ---------- Markdown ----------
L = []
L.append("# 主实验结果汇总（pilot/，本方法）\n")
L.append("- 生成: `python pilot/summarize_main_results.py`（只读 `results/*/seed_results.csv` 与 `pipeline_summary.txt`）")
L.append("- 协议: 源域训练 → 目标域按 chunk_size=800 顺序流式适配（每个 chunk 一轮 on-policy teacher+student）")
L.append("- 指标: Acc / macro-Precision / macro-Recall / macro-F1，单位 ×100，mean ± sample std (ddof=1)")
L.append("- seed 命名沿用以 `seed_results.csv` 记录为准（个别任务用 2024/2026 代替 188）")
L.append("")
L.append("## 0. 覆盖度（先看这个）\n")
L.append("| 任务 | 源→目标 | seed | n | 样本数 | chunk |")
L.append("|---|---|---|---:|---:|---:|")
for r in rows:
    L.append(f"| {r['task']} | {r['pair']} | {' '.join(r['seeds'])} | {r['n']} | "
             f"{r['n_samples'] or '—'} | {r['chunks'] or '—'} |")
missing = [r for r in rows if r["n"] < 3]
L.append("")
if missing:
    L.append(f"⚠️ **{len(missing)} 个任务 seed 不满 3 个**：" +
             "；".join(f"{r['task']} 只有 n={r['n']}（{' '.join(r['seeds'])}）" for r in missing))
    L.append("")
L.append("## 1. 主表（×100，mean±std）\n")
L.append("| 任务 | 源→目标 | n | Acc | Precision | Recall | F1 |")
L.append("|---|---|---:|---:|---:|---:|---:|")
for r in rows:
    L.append(f"| {r['task']} | {r['pair']} | {r['n']} | {fms(r['acc_mean'], r['acc_std'])} | "
             f"{fms(r['pre_mean'], r['pre_std'])} | {fms(r['rec_mean'], r['rec_std'])} | "
             f"{fms(r['f1_mean'], r['f1_std'])} |")
L.append(f"| **8 任务均值** | 任务等权 | — | **{macro['acc']*100:.2f}** | **{macro['pre']*100:.2f}** | "
         f"**{macro['rec']*100:.2f}** | **{macro['f1']*100:.2f}** |")
if full_seed_tasks:
    L.append(f"| *仅 n=3 的 {len(full_seed_tasks)} 个任务* | {','.join(r['task'] for r in full_seed_tasks)} | 3 | "
             f"{macro3['acc']*100:.2f} | {macro3['pre']*100:.2f} | {macro3['rec']*100:.2f} | {macro3['f1']*100:.2f} |")
L.append("")
L.append("说明：第一行是把 8 个任务各自的任务均值再等权平均（不含 seed 权重，因为 n 不一致）；")
L.append("第二行只用 seed 齐 3 个的 5 个任务，可作为“完整口径”的参考。")
L.append("")
L.append("## 2. 逐 chunk 学习曲线（Acc，跨 seed 平均）\n")
L.append("| 任务 | chunk数 | 曲线seed数 | 首块 | 末块 | Δ | 峰值(块) | 曲线(Acc) |")
L.append("|---|---:|---:|---:|---:|---:|---|---|")
for r in rows:
    c = chunk_curves[r["pair"]]
    if not c:
        continue
    first, last = c[0][1][0], c[-1][1][0]
    peak = max(c, key=lambda x: x[1][0])
    vals = " ".join(f"{v[1][0]*100:.1f}" for v in c)
    L.append(f"| {r['task']} | {len(c)} | {len(r['chunk_seeds'])} | {first*100:.2f} | {last*100:.2f} | "
             f"{(last-first)*100:+.2f} | {peak[1][0]*100:.2f} (chunk{peak[0]}) | {vals} |")
L.append("")
L.append("注：曲线里的 seed 数可能多于主表 n —— 带 seed 标签的块即使没写进 seed_results.csv 也画进了曲线（见第 5 节）。")
L.append("")
L.append("## 3. 逐 seed 明细（Acc）\n")
L.append("| 任务 | " + " | ".join(f"seed{s}" for s in sorted({s for r in rows for s in r['seeds']}, key=int)) + " |")
L.append("|---|" + "---:|" * len({s for r in rows for s in r['seeds']}))
all_seeds = sorted({s for r in rows for s in r["seeds"]}, key=int)
for r in rows:
    cells = [f"{r['per_seed'][s]['acc']*100:.2f}" if s in r["per_seed"] else "—" for s in all_seeds]
    L.append(f"| {r['task']} | " + " | ".join(cells) + " |")
L.append("")
L.append("## 4. 计时（含初始化）\n")
L.append("| 任务 | 总耗时均值(h) | pipeline 均值(min) | teacher 初始化(min) |")
L.append("|---|---:|---:|---:|")
for r in rows:
    L.append(f"| {r['task']} | {st.mean(r['time_total'])/3600:.2f} | {st.mean(r['time_pipeline'])/60:.0f} | "
             f"{st.mean(r['time_init'])/60:.0f} |")
L.append("")
L.append("## 5. 补录候选（summary 里有 seed 标签、但没写进 seed_results.csv）\n")
cand_any = False
for r in rows:
    for c in r.get("candidates", []):
        cand_any = True
        L.append(f"- **{r['task']} {r['pair']} · seed{c['seed']}**："
                 f"Acc {c['acc']*100:.2f} / Pre {c['pre']*100:.2f} / Rec {c['rec']*100:.2f} / F1 {c['f1']*100:.2f}"
                 f"（该任务记录里当前 n={r['n']}；纳入后 n={r['n']+1}）")
if not cand_any:
    L.append("- 无")
L.append("")
L.append("纳入全部候选后的口径变化（仅供判断，未写进主表）：\n")
L.append("| 任务 | 现口径 Acc | 纳入候选后 Acc | 现 n → 新 n |")
L.append("|---|---:|---:|---|")
for r in rows:
    cands = r.get("candidates", [])
    if not cands:
        continue
    accs = [r["per_seed"][s]["acc"] for s in r["seeds"]] + [c["acc"] for c in cands]
    m2, s2 = ms(accs)
    L.append(f"| {r['task']} | {r['acc_mean']*100:.2f}±{r['acc_std']*100:.2f} | "
             f"{m2*100:.2f}±{s2*100:.2f} | {r['n']} → {len(accs)} |")
L.append("")
L.append("## 6. 待补/风险\n")
L.append("- seed 不满 3 的任务需要补跑到 n=3，否则主表口径不统一（论文里会被质疑）。")
L.append("- seed 命名不一致（T6 用 42/108/2024，T2 用 2026）：建议统一成 42/108/188 并在表注里说明等价性。")
L.append(f"- `pipeline_summary.txt` 里有 {extra_blocks} 个早期 run 块无法归属到 seed（缺少 seed 标签且指标对不上 seed_results.csv），未纳入统计。")

with open(os.path.join(RESULTS, "main_results_summary.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(L) + "\n")

print("\n".join(L))
