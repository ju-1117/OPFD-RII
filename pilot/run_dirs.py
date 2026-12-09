# -*- coding: utf-8 -*-
"""
运行产物目录: pilot/results/{源域类别}-{目标域类别}/
- 源域类别取 SOURCE_CSV (默认 datasets/TextClassification/rec-dy/train.csv) 第二列
- 目标域类别取 TARGET_CSV (默认 datasets/veb/rec-related/all_test.csv) 第二列
运行时自动检测; 可用环境变量切换迁移方向
"""
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env_path(name, default):
    """Read a path from the environment, resolving relative paths at repo root."""
    value = os.environ.get(name)
    path = Path(value) if value else Path(default)
    return path if path.is_absolute() else ROOT / path


# All paths are relative to the repository root by default.  Override them with
# environment variables to run another transfer direction or an English task:
#   SOURCE_CSV, TARGET_CSV, SCRIPTS_BASE, SCRIPTS_BASE_EN,
#   BERT_MODEL_PATH, BERT_MODEL_PATH_EN, QWEN_MODEL_PATH
SOURCE_CSV = _env_path(
    "SOURCE_CSV", "datasets/TextClassification/rec-dy/train.csv")
TARGET_CSV = _env_path(
    "TARGET_CSV", "datasets/veb/rec-related/all_test.csv")
SCRIPTS_BASE = _env_path(
    "SCRIPTS_BASE", "scripts/TextClassification/rec-dy")
SCRIPTS_BASE_EN = _env_path(
    "SCRIPTS_BASE_EN", "scripts/TextClassification/rec-dy-en")
BERT_PATH = os.environ.get("BERT_MODEL_PATH", "bert-base-chinese")
BERT_PATH_EN = os.environ.get("BERT_MODEL_PATH_EN", "bert-base-uncased")
QWEN_MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "Qwen/Qwen2.5-7B-Instruct")


def first_category(csv_path):
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[1].strip():
                return row[1].strip()
    raise ValueError(f"csv 第二列无类别值: {csv_path}")


def domain_pair_name():
    return f"{first_category(SOURCE_CSV)}-{first_category(TARGET_CSV)}"


def results_run_dir(results_root=None):
    results_root = results_root or f"{ROOT}/pilot/results"
    d = os.path.join(results_root, domain_pair_name())
    os.makedirs(d, exist_ok=True)
    return d


def output_run_dir(output_root=None):
    """教师 adapter 目录: pilot/output/{源域}-{目标域}/, 防止跨域对实验互相覆盖"""
    output_root = output_root or f"{ROOT}/pilot/output"
    d = os.path.join(output_root, domain_pair_name())
    os.makedirs(d, exist_ok=True)
    return d


def ckpts_run_dir(ckpts_root=None):
    """学生 ckpt 目录: pilot/ckpts/{源域}-{目标域}/, 防止跨域对实验互相覆盖"""
    ckpts_root = ckpts_root or f"{ROOT}/pilot/ckpts"
    d = os.path.join(ckpts_root, domain_pair_name())
    os.makedirs(d, exist_ok=True)
    return d
