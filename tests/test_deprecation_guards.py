"""Check legacy CLI opt-in without loading models or generating reports."""

import importlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

from src.deprecation import enforce_legacy_opt_in


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("faithfulness", "faithfulness_methods", "faithfulness_suff_delta", "method_comparison")


@pytest.mark.parametrize("script", SCRIPTS)
def test_legacy_cli_exits_before_config_or_inference(script, tmp_path):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    env.pop("FORCE_LEGACY", None)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"{script}.py"), "--config", str(tmp_path / "missing.yaml")],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=20,
    )
    assert result.returncode == 2
    assert "DEPRECATED" in result.stderr
    assert "make faithfulness-v2" in result.stderr and "make method-compare-v2" in result.stderr
    assert "Traceback" not in result.stderr and "unrecognized arguments" not in result.stderr
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("opt_in", ["flag", "environment"])
def test_opt_in_allows_cli_help_without_io(script, opt_in, tmp_path):
    env = dict(os.environ)
    env.pop("FORCE_LEGACY", None)
    args = ["--force-legacy"] if opt_in == "flag" else []
    if opt_in == "environment":
        env["FORCE_LEGACY"] = "1"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"{script}.py"), *args, "--help"],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=20,
    )
    assert result.returncode == 0
    assert "DEPRECATED" in result.stderr and "--force-legacy" in result.stdout
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("opt_in", ["flag", "environment"])
def test_opt_in_reaches_real_argument_parsing_then_config_read(script, opt_in, tmp_path, monkeypatch, capsys):
    module = importlib.import_module(f"scripts.{script}")
    monkeypatch.delenv("FORCE_LEGACY", raising=False)
    args = ["--force-legacy"] if opt_in == "flag" else []
    if opt_in == "environment":
        monkeypatch.setenv("FORCE_LEGACY", "1")
    flag = "--input" if script == "faithfulness_suff_delta" else "--config"
    with pytest.raises(FileNotFoundError):
        module.main([*args, flag, str(tmp_path / "missing")])
    assert "DEPRECATED" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value", ["", "0", "true", "yes"])
def test_only_exact_environment_opt_in_is_accepted(monkeypatch, value, capsys):
    monkeypatch.setenv("FORCE_LEGACY", value)
    with pytest.raises(SystemExit) as error:
        enforce_legacy_opt_in("test.py", [])
    assert error.value.code == 2
    assert "DEPRECATED" in capsys.readouterr().err


def test_positional_force_flag_does_not_opt_in(monkeypatch):
    monkeypatch.delenv("FORCE_LEGACY", raising=False)
    with pytest.raises(SystemExit) as error:
        enforce_legacy_opt_in("test.py", ["--", "--force-legacy"])
    assert error.value.code == 2
