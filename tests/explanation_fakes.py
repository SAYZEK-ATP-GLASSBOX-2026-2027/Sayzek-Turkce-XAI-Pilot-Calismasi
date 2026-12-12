"""Small deterministic tokenizer/predictor doubles for explanation protocol tests."""

import numpy as np


class FakeTokenizer:
    mask_token = "[MASK]"
    mask_token_id = 103
    cls_token_id, sep_token_id, pad_token_id = 101, 102, 0
    all_special_tokens = ["[CLS]", "[SEP]", "[PAD]", "[MASK]", "[UNK]"]
    all_special_ids = [101, 102, 0, 103, 100]
    vocab = {"[CLS]": 101, "[SEP]": 102, "[PAD]": 0, "[MASK]": 103, "[UNK]": 100,
             "iyi": 1, "kötü": 2, "film": 3, "##di": 4}

    def tokenize(self, text):
        return text.split()

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab[t.strip()] for t in tokens]

    def prepare_for_model(self, ids, **kwargs):
        ids = [101, *ids, 102]
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "token_type_ids": [0] * len(ids)}

    def __call__(self, text, **kwargs):
        import torch

        result = self.prepare_for_model(self.convert_tokens_to_ids(text.split()))
        if kwargs.get("return_tensors") is None and "add_special_tokens" in kwargs:
            return result
        result["special_tokens_mask"] = [1, *([0] * len(text.split())), 1]
        return {key: torch.tensor([value]) for key, value in result.items()}

    def pad(self, encoded, **kwargs):
        import torch

        n = max(len(row["input_ids"]) for row in encoded)
        return {key: torch.tensor([row[key] + [0] * (n - len(row[key])) for row in encoded])
                for key in encoded[0]}


class FakePredictor:
    tokenizer = FakeTokenizer()
    id2label = {0: "Negative", 1: "Positive"}
    batch_size = 32

    def __init__(self, *args, **kwargs):
        self.batches = []

    def __call__(self, encoded_batch):
        self.batches.append(encoded_batch)
        positive = [0.5 + 0.25 * row["input_ids"].count(1) - 0.25 * row["input_ids"].count(2)
                    for row in encoded_batch]
        return np.array([[1 - p, p] for p in positive])

    def predict(self, encoded, pred_label):
        return float(self([encoded])[0, pred_label])
