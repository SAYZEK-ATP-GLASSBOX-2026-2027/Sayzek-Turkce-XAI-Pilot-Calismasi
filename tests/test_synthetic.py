"""Verify the committed behavioral probes and their reproducible generator."""

import csv
import importlib.util
import re
import subprocess
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "data/synthetic/sentiment_tr.csv"
SPEC = importlib.util.spec_from_file_location(
    "make_synthetic", PROJECT_ROOT / "scripts/make_synthetic.py"
)
GENERATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GENERATOR)


@pytest.fixture(scope="module")
def rows():
    assert CSV_PATH.is_file()
    with CSV_PATH.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["id", "text", "label", "pair_id", "tag"]
        return list(reader)


def test_row_count(rows):
    assert 30 <= len(rows) <= 50


def test_labels_are_binary_and_balanced(rows):
    labels = Counter(row["label"] for row in rows)
    assert set(labels) == {"0", "1"}
    assert abs(labels["0"] - labels["1"]) <= 2


def test_complete_minimal_pairs(rows):
    pairs = defaultdict(list)
    for row in rows:
        assert row["pair_id"]
        pairs[row["pair_id"]].append(row)
    assert len(pairs) >= 15
    for pair in pairs.values():
        assert len(pair) == 2
        assert {row["label"] for row in pair} == {"0", "1"}
        assert pair[0]["tag"] == pair[1]["tag"]
        # Exactly one token may change or be inserted/deleted (e.g. "değil").
        tokens = [re.findall(r"\w+|[^\w\s]", row["text"]) for row in pair]
        matcher = SequenceMatcher(None, tokens[0], tokens[1])
        edits = [op for op in matcher.get_opcodes() if op[0] != "equal"]
        assert len(edits) == 1
        _, start_a, end_a, start_b, end_b = edits[0]
        assert max(end_a - start_a, end_b - start_b) == 1


def test_tags_cover_all_probes(rows):
    tags = Counter(row["tag"] for row in rows)
    assert set(tags) == {"negation", "irony", "agglutination"}
    assert all(count >= 3 for count in tags.values())


def test_unique_ids_and_nonempty_text(rows):
    assert len({row["id"] for row in rows}) == len(rows)
    assert all(row["id"] and row["text"].strip() for row in rows)


def test_csv_encoding_and_line_endings():
    content = CSV_PATH.read_bytes()
    content.decode("utf-8")
    assert not content.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in content
    assert content.endswith(b"\n")


def test_seed_and_config_bounds(rows):
    settings = GENERATOR.read_settings(PROJECT_ROOT / "configs/demo.yaml")
    assert settings["seed"] == 42
    assert settings["min_rows"] <= len(rows) <= settings["max_rows"]
    assert len({row["pair_id"] for row in rows}) >= settings["min_pairs"]
    generated = GENERATOR.build_rows(settings)
    assert rows == [{key: str(value) for key, value in row.items()} for row in generated]


def test_cli_is_byte_reproducible(tmp_path):
    settings = GENERATOR.read_settings(PROJECT_ROOT / "configs/demo.yaml")
    output_path = tmp_path / "sentiment_tr.csv"
    settings["path"] = str(output_path)
    config_path = tmp_path / "demo.yaml"
    config_path.write_text(yaml.safe_dump({"synthetic_data": settings}), encoding="utf-8")
    command = [
        sys.executable,
        "-B",
        str(PROJECT_ROOT / "scripts/make_synthetic.py"),
        "--config",
        str(config_path),
    ]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, timeout=10)
    first_run = output_path.read_bytes()
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, timeout=10)
    assert output_path.read_bytes() == first_run == CSV_PATH.read_bytes()
