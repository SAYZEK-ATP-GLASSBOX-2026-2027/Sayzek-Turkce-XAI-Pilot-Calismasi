"""Prevent new analyses from overwriting existing model and explanation artifacts."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTECTED = (
    "explanations", "explanations_val", "explanations_stability", "berturk", "electra",
    "stability", "faithfulness", "faithfulness_suff_delta", "explanation_agreement", "tokenizer_report",
)


def guard_output(path: Path, project_root: Path = PROJECT_ROOT, inputs=()) -> Path:
    """Reject protected directory trees, report stems, and caller input paths."""
    path = Path(path).resolve()
    root = (Path(project_root) / "outputs").resolve()
    for name in PROTECTED:
        protected = (root / name).resolve()
        if path == protected or protected in path.parents:
            raise ValueError("protected explanation artifacts")
    if root in path.parents:
        name = path.relative_to(root).parts[0]
        if any(name == stem or name.startswith(stem + ".") for stem in PROTECTED):
            raise ValueError("protected explanation artifacts")
    for source in inputs:
        source = Path(source).resolve()
        if path == source or source in path.parents:
            raise ValueError("protected explanation artifacts")
    return path


def guard_smoke_output(path: Path, root: Path) -> Path:
    """Require every smoke artifact to remain inside its designated smoke tree."""
    path, root = Path(path).resolve(), Path(root).resolve()
    if root not in path.parents:
        raise ValueError("Smoke outputs must remain inside their smoke directory")
    return path
