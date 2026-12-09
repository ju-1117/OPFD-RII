# -*- coding: utf-8 -*-
"""
第5步: 学生软标签蒸馏增量训练 (OpenPrompt 训练循环改造)
- 损失: L = α·CE(student_logits, hard_label) + (1-α)·T²·KL(P_teacher^T ‖ P_student^T)
- P_teacher: 由 S 的 teacher_p1 还原 logits [log(1-p), log(p)], 除以 T 后 softmax
- 训练集: replay_pool.csv 全部历史高质量子集 (S1∪S2∪...)
- 蒸馏阶段不用 calibration (用户确认); BERT全参数+软模板token训练
- 固定 epochs 取最终 ckpt (chunk 阶段无真值 dev 集)

用法:
  python pilot/student_distill.py --chunk 0 --init_ckpt pilot/ckpts/student_init_seed108.ckpt \
      --out_ckpt pilot/ckpts/student_chunk0_distilled.ckpt
"""
import os
import csv
import argparse

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn.functional as F
from recommend_processor import RecommendProcessor
from openprompt import PromptDataLoader
from openprompt.utils.reproduciblity import set_seed
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW

import student_prompt as sp
from run_dirs import results_run_dir, ckpts_run_dir

REPLAY_POOL = f"{results_run_dir()}/replay_pool.csv"
INIT_CKPT = f"{ckpts_run_dir()}/student_init_seed108.ckpt"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--chunk", type=int, required=True, help="当前chunk序号 (命名用)")
    p.add_argument("--teacher_version", type=int, default=1, help="生成该S的教师版本 (命名用)")
    p.add_argument("--pool", default=REPLAY_POOL)
    p.add_argument("--init_ckpt", default=INIT_CKPT)
    p.add_argument("--out_ckpt", default=None)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=1117)
    p.add_argument("--gpu", type=str, default="0")
    return p.parse_args()


def load_pool(pool_path):
    """回放池全部历史S: examples(guid=池内行号) + guid->teacher_p1 映射"""
    from openprompt.data_utils.utils import InputExample
    examples, guid2p1 = [], {}
    with open(pool_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = {name: i for i, name in enumerate(header)}
        n = 0
        for row in reader:
            ex = InputExample(guid=str(n), text_a=row[idx["text"]].strip(),
                              text_b=row[idx["reasoning"]].strip(),
                              label=int(row[idx["hard_label"]]))
            examples.append(ex)
            guid2p1[str(n)] = float(row[idx["teacher_p1"]])
            n += 1
    print(f"[pool] {len(examples)} rows from {pool_path}")
    assert examples, "回放池为空, 请先运行 build_S.py"
    return examples, guid2p1


def distill_loss(student_logits, hard_label, teacher_p1, alpha, temp):
    """L = α·CE + (1-α)·T²·KL(P_teacher^T ‖ P_student^T)"""
    ce = F.cross_entropy(student_logits, hard_label)

    eps = 1e-8
    t_logits = torch.stack([torch.log(1 - teacher_p1 + eps), torch.log(teacher_p1 + eps)], dim=-1)
    p_teacher_t = F.softmax(t_logits / temp, dim=-1)

    log_p_student_t = F.log_softmax(student_logits / temp, dim=-1)
    kl = (p_teacher_t * (F.log_softmax(t_logits / temp, dim=-1) - log_p_student_t)).sum(dim=-1).mean()

    return alpha * ce + (1 - alpha) * (temp ** 2) * kl, ce.item(), kl.item()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    set_seed(args.seed)

    if args.out_ckpt is None:
        args.out_ckpt = f"{ckpts_run_dir()}/student_chunk{args.chunk}_v{args.teacher_version}.ckpt"

    examples, guid2p1 = load_pool(args.pool)

    class A:
        template_id = 0
        seed = args.seed
    model, tokenizer, WrapperClass = sp.build_model(A)
    model.load_state_dict(torch.load(args.init_ckpt, map_location="cuda"))

    train_loader = PromptDataLoader(
        dataset=examples, template=model.template, tokenizer=tokenizer,
        tokenizer_wrapper_class=WrapperClass, max_seq_length=sp.MAX_SEQ_LEN,
        decoder_max_length=3, batch_size=args.batch_size, shuffle=True,
        teacher_forcing=False, predict_eos_token=False, truncate_method="tail")

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer = AdamW(
        [{"params": [p for n, p in model.plm.named_parameters() if not any(nd in n for nd in no_decay)],
          "weight_decay": 0.01},
         {"params": [p for n, p in model.plm.named_parameters() if any(nd in n for nd in no_decay)],
          "weight_decay": 0.0}],
        lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=len(train_loader) * args.epochs)

    os.makedirs(os.path.dirname(args.out_ckpt), exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        tot = tot_ce = tot_kl = 0.0
        nb = 0
        for batch in train_loader:
            batch = batch.cuda()
            hard_label = batch["label"]
            teacher_p1 = torch.tensor([guid2p1[g] for g in batch["guid"]],
                                      dtype=torch.float32, device=hard_label.device)
            logits = model(batch)
            loss, ce_v, kl_v = distill_loss(logits, hard_label, teacher_p1, args.alpha, args.temp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            tot += loss.item(); tot_ce += ce_v; tot_kl += kl_v; nb += 1
        print(f"Epoch {epoch}: loss={tot/nb:.4f} CE={tot_ce/nb:.4f} KL={tot_kl/nb:.4f}", flush=True)

    torch.save(model.state_dict(), args.out_ckpt)
    print(f"[done] distilled student saved to {args.out_ckpt}")


if __name__ == "__main__":
    main()
