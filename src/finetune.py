"""Fine-tune sentiment models with shared data and reproducible settings."""

from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.data import PROJECT_ROOT, load_finetune_splits, tokenize
from src.models import load_classifier


def compute_metrics(prediction):
    """Measure accuracy and macro-F1 over both sentiment classes."""
    logits = prediction.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    labels = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(prediction.label_ids, labels)),
        "f1_macro": float(f1_score(
            prediction.label_ids, labels, labels=[0, 1], average="macro", zero_division=0
        )),
    }


def finetune(
    model_key: str, config: dict, max_steps: int | None = None, smoke: bool = False
) -> dict:
    """Train one configured model; smoke runs always stop after twenty steps."""
    set_seed(42)
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be positive when supplied.")
    settings = config["training"]
    model_settings = config["models"][model_key]
    output_dir = Path(model_settings.get("output_dir", f"outputs/{model_key}"))
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    if smoke:
        output_dir /= "smoke"

    train_ds, val_ds = load_finetune_splits(config)
    model, tokenizer, _ = load_classifier(model_settings["hf_name"])
    train_ds = tokenize(train_ds, tokenizer, settings["max_length"])
    val_ds = tokenize(val_ds, tokenizer, settings["max_length"])
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        seed=42,
        data_seed=42,
        learning_rate=float(settings["learning_rate"]),
        per_device_train_batch_size=settings["per_device_train_batch_size"],
        per_device_eval_batch_size=settings["per_device_eval_batch_size"],
        num_train_epochs=settings["num_train_epochs"],
        weight_decay=settings["weight_decay"],
        warmup_ratio=settings["warmup_ratio"],
        optim="adamw_torch",
        max_steps=20 if smoke else (max_steps if max_steps is not None else -1),
        save_strategy="no" if smoke else "epoch",
        eval_strategy="no" if smoke else "epoch",
        logging_steps=5,
        load_best_model_at_end=not smoke,
        metric_for_best_model=settings.get("metric_for_best_model", "f1_macro"),
        greater_is_better=True,
        save_total_limit=2,
        report_to=[],
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    metrics = dict(trainer.train().metrics)
    if not smoke:
        metrics.update(trainer.evaluate())
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        trainer.save_metrics("all", metrics)
        trainer.save_state()
    return metrics
