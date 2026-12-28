# OPFD-RII: On-Policy Filtered Distillation for Streaming Recommendation Intent Identification

Anonymous code release for double-blind review.

This repository contains the code used to run the main experiments for
**OPFD-RII**, a closed-loop teacher-student method for streaming recommendation
intent identification (RII) in live-streaming sales. Only the main pipeline and
the main result-table script are included; baseline, plotting, and API scripts
are not part of this release.

## Method overview

Each transfer task provides a labeled **source** domain and an unlabeled
**target** stream. The target stream is split into consecutive chunks of 800
bullet chats. A large teacher and a small student are initialized on the source
domain only, and then adapted chunk by chunk:

1. **Teacher soft labels.** Qwen2.5-7B-Instruct + LoRA scores every bullet chat
   in the current chunk. The probability of intent is read from the logits of
   the single-token answers `0` and `1`.
2. **Confidence-gated selection.** The current student also scores the chunk.
   Teacher probabilities in `[0.4, 0.6)` are discarded; the remaining samples
   keep the teacher's hard label and are marked consistent or corrected using a
   `|p_T - p_S| < 0.3` diagnostic.
3. **Teacher continuation.** The teacher LoRA adapter is trained for one epoch
   on the retained set `S_t` with a reduced learning rate.
4. **Student distillation.** The student (bert-base-chinese + P-Tuning,
   OpenPrompt) is trained on the accumulated replay pool `M_t = M_{t-1} ∪ S_t`
   with a CE + KL objective (`alpha=0.5`, temperature `2`).
5. **Immediate evaluation.** The updated student is evaluated on the current
   chunk. Target labels are read only for scoring, never for training or
   selection.

The default hyperparameters match the released experiment scripts:
LoRA `r=16, alpha=32`, teacher learning rate `1e-4` for initialization and
`1e-5` for continuation, student learning rate `2e-5`, 50-shot per class for
student initialization, and 200 support samples for contextual calibration.

## Repository layout

```text
pilot/                       main-experiment code
  finetune_lora.py           teacher LoRA initialization
  student_prompt.py          student P-Tuning initialization / inference
  teacher_softlabel.py       teacher soft labels per chunk
  build_S.py                 confidence-gated selection + replay pool
  finetune_lora_continue.py  teacher continuation on S_t
  student_distill.py         student distillation on the replay pool
  eval_chunk.py              per-chunk student evaluation
  run_pipeline.py            one-seed chunk loop
  run_seeds.py               multi-seed driver
  summarize_main_results.py  main result table
  run_dirs.py                output-directory and path configuration
  recommend_processor.py     self-contained CSV reader for OpenPrompt
scripts/TextClassification/
  rec-dy/                    Chinese P-Tuning template and verbalizer
  rec-dy-en/                 English P-Tuning template and verbalizer
datasets/
  TextClassification/rec-dy source-domain data (default: Jewelry)
  veb/rec-related           target stream (default: Household)
all_data/                    raw labeled data for all eight domains
pilot/results/               generated per-run artifacts (ignored by git)
```

## Data

All CSV files are headerless and use five columns:

```text
sample_id, category, bullet_chat, label (0/1), reasoning
```

`all_data/` contains the eight domains used by the transfer tasks:

| Task | Source | Target | Language |
|---|---|---|---|
| T1 | 生鲜水果 | 美食饮料 | zh |
| T2 | 美食饮料 | 生鲜水果 | zh |
| T3 | 服饰鞋履 | 珠宝首饰 | zh |
| T4 | 健康养生 | 服饰鞋履 | zh |
| T5 | 珠宝首饰 | 生活日杂 | zh |
| T6 | 生鲜水果 | 健康养生 | zh |
| T7 | Apparel & Footwear | Toy & Handicraft | en |
| T8 | Toy & Handicraft | Apparel & Footwear | en |

The files in `datasets/` are a convenience copy of the default source/target
pair (T5). To run another direction, point the environment variables at the
corresponding files in `all_data/`; no file needs to be overwritten:

```bash
export SOURCE_CSV="all_data/生鲜水果.csv"
export TARGET_CSV="all_data/美食饮料.csv"
```

For T7/T8, also select the English student template and backbone:

```bash
export TASK_LANG=en
export BERT_MODEL_PATH=bert-base-uncased
export SCRIPTS_BASE=scripts/TextClassification/rec-dy-en
```

The data are derived from publicly available live-stream bullet chats. Original
sample IDs are retained for traceability; they are not author identifiers.

## Environment

The original experiments used two Python environments because OpenPrompt 1.0.1
is pinned to an older Transformers release. The teacher and the orchestration
scripts run in the teacher environment; the student scripts run in the
student environment.

```bash
# Teacher / orchestration environment
pip install -r requirements-teacher.txt

# Student environment (example name: opfd)
conda create -n opfd python=3.10 -y
conda activate opfd
pip install -r requirements-student.txt
```

Model paths default to the Hugging Face model names and can be overridden:

```bash
export QWEN_MODEL_PATH=Qwen/Qwen2.5-7B-Instruct
export BERT_MODEL_PATH=bert-base-chinese
export BERT_MODEL_PATH_EN=bert-base-uncased
export PY_STUDENT=/path/to/opfd/bin/python
```

`PY_STUDENT` is used by `run_pipeline.py` and `run_seeds.py` to launch the
student-side scripts. If it is not set, `sys.executable` is used.

## Reproducing the main results

One direction, one seed, end to end:

```bash
export SOURCE_CSV="all_data/生鲜水果.csv"
export TARGET_CSV="all_data/美食饮料.csv"
export PY_STUDENT=/path/to/opfd/bin/python

python pilot/finetune_lora.py --seed 108 --gpu 0
"$PY_STUDENT" pilot/student_prompt.py --mode train_init --seed 108 --gpu 0
python pilot/run_pipeline.py --chunks 0 1 2 3 --seed 108
```

The multi-seed driver performs the three initialization/pipeline stages for
each seed and automatically covers every chunk of the target stream:

```bash
python pilot/run_seeds.py --seeds 108 --gpu 0
```

Useful variant:

```bash
# Re-run only the chunk loop with an existing student checkpoint
python pilot/run_pipeline.py --chunks 0 1 2 3 --seed 108 \
    --init_student_ckpt pilot/ckpts/<pair>/student_init_seed108.ckpt
```

The chunk size is fixed at 800 in the implementation. Target labels are only
used by `eval_chunk.py` and the summarization script.

## Generated artifacts

Running the pipeline creates `pilot/results/<source>-<target>/` with per-seed
metrics, per-chunk metrics, and logs. These artifacts are ignored by git and are
not part of the release. After the main experiments finish, regenerate the main
table with:

```bash
python pilot/summarize_main_results.py
```

Checkpoints and raw per-sample predictions are also not released.

## Notes on anonymity

This repository contains no author names, affiliations, personal home
directories, API keys, or IDE metadata. Scripts use paths relative to the
repository root and environment variables for model locations. If you reuse
the code, please keep the anonymous citation.

## Third-party components

`pilot/recommend_processor.py` is adapted from OpenPrompt
(https://github.com/thunlp/OpenPrompt, Apache-2.0). Qwen2.5 and BERT are used
under their respective model licenses.
