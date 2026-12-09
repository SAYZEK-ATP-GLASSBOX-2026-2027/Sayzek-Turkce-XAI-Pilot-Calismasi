"""Load binary sentiment classifiers from Hugging Face or its local cache."""

import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_classifier(name: str):
    """Return a two-label model, tokenizer, and the best available device."""
    offline = any(
        os.environ.get(variable, "").upper() in {"1", "ON", "YES", "TRUE"}
        for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=offline)
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        num_labels=2,
        id2label={0: "Negative", 1: "Positive"},
        label2id={"Negative": 0, "Positive": 1},
        local_files_only=offline,
    )
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return model.to(device), tokenizer, device
