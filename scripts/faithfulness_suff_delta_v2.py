"""Summarize v2 sufficiency using the legacy paired-delta arithmetic per method."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.faithfulness_suff_delta import read_deltas, summarize
from scripts.faithfulness_v2 import method_modes, new_output_paths


FIELDS = ["source", "method", "model", "k", "mode", "n_examples", "delta_suff_mean",
          "delta_suff_ci_lo", "delta_suff_ci_hi"]


def read_method_deltas(stream):
    """Adapt score column names, retaining separate groups for each method."""
    reader = csv.DictReader(stream)
    required = {"source", "method", "model", "id", "k", "mode", "sufficiency_score",
                "sufficiency_random_mean"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("Input CSV is missing required v2 sufficiency columns")
    by_method = {}
    for row in reader:
        method_modes(row["method"], (row["mode"],))
        by_method.setdefault(row["method"], []).append(row)
    groups = {}
    for method, rows in by_method.items():
        adapted = StringIO()
        fields = ["source", "model", "id", "k", "mode", "sufficiency_shap", "sufficiency_random_mean"]
        writer = csv.DictWriter(adapted, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{field: row[field] for field in fields if field != "sufficiency_shap"},
                             "sufficiency_shap": row["sufficiency_score"]})
        adapted.seek(0)
        groups[method] = read_deltas(adapted)
    return groups


def main(argv=None, *, base_dir=None):
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "outputs/faithfulness_v2.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    args = parser.parse_args(argv)
    if args.bootstrap_repeats < 1:
        parser.error("--bootstrap-repeats must be positive")
    csv_path, json_path = new_output_paths(root, "faithfulness_suff_delta_v2")
    if args.input.resolve() in (csv_path.resolve(), json_path.resolve()):
        parser.error("Input and output paths must be distinct")
    with args.input.open(encoding="utf-8", newline="") as handle:
        groups = read_method_deltas(handle)
    report = {"config": {"bootstrap_repeats": args.bootstrap_repeats, "seed": args.seed}, "groups": {}}
    rows = []
    for method, method_groups in sorted(groups.items()):
        legacy = summarize(method_groups, repeats=args.bootstrap_repeats, seed=args.seed)
        for (source, model, k, mode) in sorted(method_groups):
            summary = legacy["groups"][f"{source}|{model}|k={k}|{mode}"]
            report["groups"][f"{source}|{method}|{model}|k={k}|{mode}"] = summary
            rows.append({"source": source, "method": method, "model": model, "k": k, "mode": mode,
                         "n_examples": summary["n_examples"], "delta_suff_mean": summary["delta_suff_mean"],
                         "delta_suff_ci_lo": summary["delta_suff_ci95"][0],
                         "delta_suff_ci_hi": summary["delta_suff_ci95"][1]})
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
    print(json.dumps({"n_groups": len(rows), "config": report["config"]}))
    return report


if __name__ == "__main__":
    main()
