# -*- coding: utf-8 -*-
"""CSV reader for the bullet-chat recommendation-intent dataset.

Adapted from OpenPrompt's text-classification data processors
(https://github.com/thunlp/OpenPrompt, Apache-2.0).  Keeping the class here
makes the repository self-contained: the released OpenPrompt does not ship a
``RecommendProcessor``.

Input format: headerless 5-column CSV
    sample_id, category, text, label (0/1), reasoning
``text_a`` is the bullet chat and ``text_b`` is the annotation reasoning.
"""

import csv

from openprompt.data_utils.data_processor import DataProcessor
from openprompt.data_utils.utils import InputExample


class RecommendProcessor(DataProcessor):
    """Live-stream bullet-chat recommendation-intent binary classification."""

    def __init__(self):
        super().__init__()
        self.labels = ["0", "1"]

    def get_labels(self):
        return self.labels

    def get_train_examples(self, data_dir):
        return self.get_examples(data_dir, "train")

    def get_test_examples(self, data_dir):
        return self.get_examples(data_dir, "test")

    def get_examples(self, data_dir, split):
        return self.get_examples_by_path(
            f"{data_dir}/{split}.csv"
        )

    def get_examples_by_path(self, csv_path):
        examples = []
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.reader(f)
            for idx, row in enumerate(reader):
                if len(row) < 5:
                    continue
                sample_id, _, content, label, reasoning = row
                if label.strip() not in ("0", "1") or not content.strip():
                    continue
                text_a = content.replace("\\", " ").strip()
                text_b = reasoning.replace("\\", " ").strip()
                example = InputExample(
                    guid=str(idx), text_a=text_a, text_b=text_b, label=int(label)
                )
                examples.append(example)
        print(
            "RecommendProcessor: {} examples from {}".format(
                len(examples), csv_path
            )
        )
        return examples
