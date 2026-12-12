"""Require explicit opt-in before running the invalid legacy masking pipeline."""

import os
import sys


def enforce_legacy_opt_in(script_name: str, argv: list[str]) -> None:
    """Warn on stderr and exit(2) unless a flag or FORCE_LEGACY=1 opts in."""
    print(
        f"DEPRECATED: {script_name}: T012 öncesi hatalı maskeleme (SHAP token string→id). "
        "Bu çıktılar analizlerde kullanılmamalıdır. Güncel yol: make faithfulness-v2 ve "
        "make method-compare-v2. Eski davranışı açmak için --force-legacy veya FORCE_LEGACY=1.",
        file=sys.stderr,
    )
    # Ignore flag-like positional values following the argparse end-of-options marker.
    options = argv[:argv.index("--")] if "--" in argv else argv
    if "--force-legacy" not in options and os.environ.get("FORCE_LEGACY") != "1":
        sys.exit(2)
