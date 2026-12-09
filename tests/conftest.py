"""Keep model tests strictly offline and skip incomplete local snapshots."""

import json
import os
from pathlib import Path
import sys

import pytest


# Set these before any test imports transformers, datasets, or huggingface_hub.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def hf_cache_has(model_name: str) -> bool:
    """Check config, tokenizer, and all weight shards using only filesystem reads."""
    default_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    hf_home = Path(os.environ.get("HF_HOME", default_home / "huggingface"))
    cache = Path(os.environ.get(
        "TRANSFORMERS_CACHE",
        os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", hf_home / "hub")),
    ))
    repository = cache / ("models--" + model_name.replace("/", "--"))
    reference = repository / "refs/main"
    if not reference.is_file():
        return False
    snapshot = repository / "snapshots" / reference.read_text(encoding="utf-8").strip()
    if not all((snapshot / name).is_file() for name in ("config.json", "tokenizer_config.json")):
        return False
    if not any((snapshot / name).is_file() for name in (
        "tokenizer.json", "vocab.txt", "sentencepiece.bpe.model", "spiece.model"
    )):
        return False
    if any((snapshot / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")):
        return True
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = snapshot / name
        if index.is_file():
            shards = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
            if shards and all((snapshot / shard).is_file() for shard in set(shards.values())):
                return True
    return False


@pytest.fixture(scope="session")
def cached_berturk():
    name = "dbmdz/bert-base-turkish-cased"
    if not hf_cache_has(name):
        pytest.skip(f"No complete local cache for {name}; a human must run make fetch.")
    return name
