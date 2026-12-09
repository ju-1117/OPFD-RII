# -*- coding: utf-8 -*-
"""
学生模型 (bert-base-chinese + OpenPrompt) —— 初始 few-shot 训练 / chunk 软标签预测
- 替代 RecdyProcessor (不在本机): 自定义加载 headerless 5列 csv
  (sample_id, 类别, 弹幕文本, 标签, 理由); text_a=弹幕, text_b=理由
- 模板: scripts/TextClassification/rec-dy/ptuning_template.txt (choice 0, soft prompt)
- 词表: scripts/TextClassification/rec-dy/manual_verbalizer.txt (2行=label 0/1, 逗号分隔)
- calibration: 200条support集 contextual calibration (与autoautorun口径一致)

运行环境: conda env `opfd` (openprompt 1.0.1 + transformers 4.38.2)
用法:
  训练初始学生:
    python pilot/student_prompt.py --mode train_init
  对 chunk csv 打学生软标签:
    python pilot/student_prompt.py --mode predict --input <csv> --out <csv> --ckpt <ckpt>
"""
import os
import csv
import time
import argparse

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from recommend_processor import RecommendProcessor
from openprompt.data_utils.data_sampler import FewShotSampler
from openprompt import PromptDataLoader, PromptForClassification
from openprompt.prompts import ManualVerbalizer, PtuningTemplate
from openprompt.plms import load_plm
from openprompt.utils.calibrate import calibrate
from openprompt.utils.reproduciblity import set_seed
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW

from run_dirs import ckpts_run_dir, SOURCE_CSV, BERT_PATH, SCRIPTS_BASE

# ---------------- 路径配置 ----------------
TRAIN_CSV = str(SOURCE_CSV)
CKPT_DIR = ckpts_run_dir()

CLASS_LABELS = ["0", "1"]  # 与 manual_verbalizer.txt 行顺序一致: 行1=label0(闲聊), 行2=label1(推荐)
MAX_SEQ_LEN = 256


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train_init", "predict"], required=True)
    p.add_argument("--train_csv", default=TRAIN_CSV)
    p.add_argument("--input_csv", default=None, help="predict模式: 待打标csv (5列, 同train格式)")
    p.add_argument("--out_csv", default=None, help="predict模式: 输出路径")
    p.add_argument("--ckpt", default=os.path.join(CKPT_DIR, "student_init_seed108.ckpt"))
    p.add_argument("--shot", type=int, default=50)
    p.add_argument("--seed", type=int, default=1117)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--learning_rate", type=float, default=4e-5)
    p.add_argument("--max_epochs", type=int, default=15)
    p.add_argument("--template_id", type=int, default=0)
    p.add_argument("--gpu", type=str, default="1")
    return p.parse_args()


def load_examples(csv_path, with_label=True):
    """用 RecommendProcessor (opfd openprompt 内新增) 加载, text_a=弹幕, text_b=理由"""
    examples = RecommendProcessor().get_examples_by_path(csv_path)
    if not with_label:
        for ex in examples:
            ex.label = None
    print(f"[data] {csv_path}: {len(examples)} examples")
    return examples


def build_model(args):
    plm, tokenizer, model_config, WrapperClass = load_plm("bert", BERT_PATH)
    template = PtuningTemplate(model=plm, tokenizer=tokenizer).from_file(
        f"{SCRIPTS_BASE}/ptuning_template.txt", choice=args.template_id)
    verbalizer = ManualVerbalizer(tokenizer, classes=CLASS_LABELS).from_file(
        f"{SCRIPTS_BASE}/manual_verbalizer.txt")
    model = PromptForClassification(plm=plm, template=template, verbalizer=verbalizer,
                                    freeze_plm=False)
    model.cuda()
    return model, tokenizer, WrapperClass


def make_loader(model, tokenizer, WrapperClass, examples, batch_size, shuffle=False):
    return PromptDataLoader(
        dataset=examples, template=model.template, tokenizer=tokenizer,
        tokenizer_wrapper_class=WrapperClass, max_seq_length=MAX_SEQ_LEN,
        decoder_max_length=3, batch_size=batch_size, shuffle=shuffle,
        teacher_forcing=False, predict_eos_token=False, truncate_method="tail")


def apply_calibration(model, tokenizer, WrapperClass, train_examples, args):
    sampler = FewShotSampler(num_examples_total=200, also_sample_dev=False)
    support = sampler(train_examples, seed=args.seed)
    loader = make_loader(model, tokenizer, WrapperClass, support, args.batch_size, shuffle=False)
    cc_logits = calibrate(model, loader)
    model.verbalizer.register_calibrate_logits(cc_logits)
    print(f"[calibration] registered, support={len(support)}")


@torch.no_grad()
def predict_soft(model, dataloader):
    """返回 (labels, p1_list, preds): P(1)=verbalizer二类logits的softmax"""
    model.eval()
    labels, p1_list = [], []
    for inputs in dataloader:
        inputs = inputs.cuda()
        logits = model(inputs)
        probs = torch.softmax(logits.float(), dim=-1)
        p1_list.extend(probs[:, 1].cpu().tolist())
        labels.extend(inputs["label"].cpu().tolist())
    preds = [1 if p >= 0.5 else 0 for p in p1_list]
    return labels, p1_list, preds


def train_init(args):
    t_start = time.time()
    set_seed(args.seed)
    train_all = load_examples(args.train_csv, with_label=True)

    model, tokenizer, WrapperClass = build_model(args)
    apply_calibration(model, tokenizer, WrapperClass, train_all, args)

    sampler = FewShotSampler(num_examples_per_label=args.shot, also_sample_dev=True,
                             num_examples_per_label_dev=args.shot)
    train_ex, dev_ex = sampler(train_all, seed=args.seed)
    print(f"[fewshot] train={len(train_ex)} dev={len(dev_ex)}")

    train_loader = make_loader(model, tokenizer, WrapperClass, train_ex, args.batch_size, shuffle=True)
    dev_loader = make_loader(model, tokenizer, WrapperClass, dev_ex, args.batch_size)

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer = AdamW(
        [{"params": [p for n, p in model.plm.named_parameters() if not any(nd in n for nd in no_decay)],
          "weight_decay": 0.01},
         {"params": [p for n, p in model.plm.named_parameters() if any(nd in n for nd in no_decay)],
          "weight_decay": 0.0}],
        lr=args.learning_rate)
    tot_step = len(train_loader) * args.max_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=tot_step)
    loss_func = torch.nn.CrossEntropyLoss()

    os.makedirs(CKPT_DIR, exist_ok=True)
    best_val_acc = 0
    for epoch in range(args.max_epochs):
        model.train()
        tot_loss = 0
        for inputs in train_loader:
            inputs = inputs.cuda()
            logits = model(inputs)
            loss = loss_func(logits, inputs["label"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            tot_loss += loss.item()

        labels, _, preds = predict_soft(model, dev_loader)
        val_acc = accuracy_score(labels, preds)
        print(f"Epoch {epoch}: val_acc={val_acc:.4f} loss={tot_loss:.4f}", flush=True)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.ckpt)
    print(f"[done] best val_acc={best_val_acc:.4f}, saved {args.ckpt}")
    # 记录 init 成本, 供 run_pipeline 汇总
    import json
    with open(os.path.join(CKPT_DIR, "init_cost_student.json"), "w", encoding="utf-8") as f:
        json.dump({"wall_sec": round(time.time() - t_start, 1),
                   "best_val_acc": round(best_val_acc, 4)}, f)


def predict(args):
    set_seed(args.seed)
    examples = load_examples(args.input_csv, with_label=True)
    model, tokenizer, WrapperClass = build_model(args)
    model.load_state_dict(torch.load(args.ckpt, map_location="cuda"))
    loader = make_loader(model, tokenizer, WrapperClass, examples, args.batch_size)
    labels, p1_list, preds = predict_soft(model, loader)

    acc = accuracy_score(labels, preds)
    pre = precision_score(labels, preds, average="macro")
    rec = recall_score(labels, preds, average="macro")
    f1 = f1_score(labels, preds, average="macro")
    print(f"[metrics] Acc={acc:.4f} Pre={pre:.4f} Rec={rec:.4f} F1={f1:.4f}")

    with open(args.input_csv, "r", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if len(r) >= 5]
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "category", "text", "true_label", "student_p1", "student_pred"])
        for row, p1, pred in zip(rows, p1_list, preds):
            writer.writerow([row[0], row[1], row[2], row[3], f"{p1:.6f}", pred])
    print(f"[done] saved {args.out_csv}")


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.mode == "train_init":
        train_init(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
