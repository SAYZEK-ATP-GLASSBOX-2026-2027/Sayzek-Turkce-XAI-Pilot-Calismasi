"""Summarize paired sufficiency differences from an existing CSV report."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys
from typing import TextIO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deprecation import enforce_legacy_opt_in
from src.faithfulness import bootstrap_ci


FIELDS = [
    "source", "model", "k", "mode", "n_examples", "delta_suff_mean",
    "delta_suff_ci_lo", "delta_suff_ci_hi",
]
GroupKey = tuple[str, str, int, str]


def read_deltas(stream: TextIO) -> dict[GroupKey, list[float]]:
    """Read finite paired differences, omitting incomplete or nonfinite rows."""
    reader = csv.DictReader(stream)
    required = {"source", "model", "id", "k", "mode",
                "sufficiency_shap", "sufficiency_random_mean"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("Input CSV is missing required sufficiency columns")
    groups = {}
    for row in reader:
        if any(not (row.get(field) or "").strip() for field in required):
            continue
        try:
            k = int(row["k"])
            shap = float(row["sufficiency_shap"])
            random = float(row["sufficiency_random_mean"])
        except ValueError:
            continue
        delta = random - shap
        if k < 1 or not all(math.isfinite(value) for value in (shap, random, delta)):
            continue
        key = (row["source"].strip(), row["model"].strip(), k, row["mode"].strip())
        groups.setdefault(key, []).append(delta)
    return groups


def summarize(groups: dict[GroupKey, list[float]], *, repeats: int = 1000, seed: int = 42) -> dict:
    """Bootstrap the mean of the example-level paired differences per group."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("bootstrap_repeats must be a positive integer")
    return {
        "config": {"bootstrap_repeats": repeats, "seed": seed},
        "groups": {
            f"{source}|{model}|k={k}|{mode}": {
                "n_examples": len(values),
                "delta_suff_mean": mean(values),
                "delta_suff_ci95": bootstrap_ci(values, repeats=repeats, seed=seed),
            }
            for (source, model, k, mode), values in sorted(groups.items())
        },
    }


def main(argv=None):
    enforce_legacy_opt_in("faithfulness_suff_delta.py", sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-legacy", action="store_true", help="Allow deprecated masking")
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "outputs/faithfulness.csv")
    parser.add_argument("--json-out", type=Path, default=PROJECT_ROOT / "outputs/faithfulness_suff_delta.json")
    parser.add_argument("--csv-out", type=Path, default=PROJECT_ROOT / "outputs/faithfulness_suff_delta.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    args = parser.parse_args(argv)
    if args.bootstrap_repeats < 1:
        parser.error("--bootstrap-repeats must be positive")
    if len({path.resolve() for path in (args.input, args.json_out, args.csv_out)}) != 3:
        parser.error("Input and output paths must be distinct")
    with args.input.open(encoding="utf-8", newline="") as handle:
        groups = read_deltas(handle)
    report = summarize(groups, repeats=args.bootstrap_repeats, seed=args.seed)
    for path in (args.json_out, args.csv_out):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8",
    )
    with args.csv_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for (source, model, k, mode) in sorted(groups):
            summary = report["groups"][f"{source}|{model}|k={k}|{mode}"]
            writer.writerow({
                "source": source, "model": model, "k": k, "mode": mode,
                "n_examples": summary["n_examples"], "delta_suff_mean": summary["delta_suff_mean"],
                "delta_suff_ci_lo": summary["delta_suff_ci95"][0],
                "delta_suff_ci_hi": summary["delta_suff_ci95"][1],
            })
    print(json.dumps({"n_groups": len(groups), "config": report["config"]}))
    return report


if __name__ == "__main__":
    main()
