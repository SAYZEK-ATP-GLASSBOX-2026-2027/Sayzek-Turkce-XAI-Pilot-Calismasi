"""Compare SHAP deltas, using the saved paired sufficiency CI for legacy v1.

The v1 main JSON has no paired sufficiency interval. Read that interval from
faithfulness_suff_delta.json; subtracting marginal intervals would be invalid.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.faithfulness_v2 import new_output_paths


FIELDS = ["source", "model", "k", "mode", "metric", "v1_mean", "v1_ci_lo", "v1_ci_hi",
          "v2_mean", "v2_ci_lo", "v2_ci_hi", "v2_n_skipped_alignment",
          "sign_changed", "ci_covers_zero_v1", "ci_covers_zero_v2"]


def compare(v1, v2, v1_suff):
    """Compare matching groups; null estimates yield null comparison flags."""
    rows = []
    for source, methods in sorted(v2["summary"].items()):
        for model, by_k in sorted(methods.get("shap", {}).items()):
            for k, modes in sorted(by_k.items()):
                if k == "n_skipped_alignment":
                    continue
                for mode, current in sorted(modes.items()):
                    old = v1["summary"][source][model][k][mode]
                    for metric in ("comprehensiveness_delta", "sufficiency_delta"):
                        if metric == "comprehensiveness_delta":
                            old_mean, old_ci = old["delta_mean"], old["delta_ci95"]
                        else:
                            saved = v1_suff["groups"][f"{source}|{model}|{k}|{mode}"]
                            old_mean, old_ci = saved["delta_suff_mean"], saved["delta_suff_ci95"]
                        new_mean, new_ci = current[metric + "_mean"], current[metric + "_ci95"]
                        estimates = (old_mean, *old_ci, new_mean, *new_ci)
                        if any(value is not None and not math.isfinite(value) for value in estimates):
                            raise ValueError("Comparison estimates must be finite or null")
                        for lo, hi in (old_ci, new_ci):
                            if lo is not None and hi is not None and lo > hi:
                                raise ValueError("Confidence interval bounds are reversed")

                        def covers_zero(ci):
                            return None if None in ci else ci[0] <= 0 <= ci[1]

                        def sign(value):
                            return (value > 0) - (value < 0)

                        rows.append({
                            "source": source, "model": model, "k": int(k.removeprefix("k=")),
                            "mode": mode, "metric": metric,
                            "v1_mean": old_mean, "v1_ci_lo": old_ci[0], "v1_ci_hi": old_ci[1],
                            "v2_mean": new_mean, "v2_ci_lo": new_ci[0], "v2_ci_hi": new_ci[1],
                            "v2_n_skipped_alignment": by_k.get(
                                "n_skipped_alignment", current.get("n_skipped_alignment", 0)),
                            "sign_changed": None if old_mean is None or new_mean is None
                            else sign(old_mean) != sign(new_mean),
                            "ci_covers_zero_v1": covers_zero(old_ci), "ci_covers_zero_v2": covers_zero(new_ci),
                        })
    return rows


def main(argv=None, *, base_dir=None):
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, default=root / "outputs/faithfulness.json")
    parser.add_argument("--v2", type=Path, default=root / "outputs/faithfulness_v2.json")
    parser.add_argument("--v1-suff", type=Path, default=root / "outputs/faithfulness_suff_delta.json")
    args = parser.parse_args(argv)
    csv_path, json_path = new_output_paths(root, "faithfulness_v1_vs_v2")
    if any(path.resolve() in (csv_path.resolve(), json_path.resolve()) for path in
           (args.v1, args.v2, args.v1_suff)):
        parser.error("Input and output paths must be distinct")
    loaded = [json.loads(path.read_text(encoding="utf-8")) for path in (args.v1, args.v2, args.v1_suff)]
    rows = compare(*loaded)
    report = {"inputs": {"v1": str(args.v1), "v2": str(args.v2), "v1_suff": str(args.v1_suff)},
              "rows": rows}
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
    print(json.dumps({"n_rows": len(rows)}))
    return report


if __name__ == "__main__":
    main()
