"""Verify the initial Streamlit page without starting live SHAP or a server."""

from pathlib import Path
import sys
from types import ModuleType

import pytest
import yaml

from conftest import hf_cache_has

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("missing_explanations", [False, True])
def test_app_smoke(monkeypatch, missing_explanations):
    """Render the default pair, including the missing-precomputation fallback."""
    if not hf_cache_has("dbmdz/bert-base-turkish-cased"):
        pytest.skip("No complete local BERTurk cache; a human must run make fetch.")
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")

    def forbid_live_shap(*args, **kwargs):
        pytest.fail("The initial page must never compute live SHAP")

    # Guard the lazy shared entry point without importing SHAP or classifiers.
    explain_stub = ModuleType("src.explain")
    explain_stub.explain_sentence = forbid_live_shap
    monkeypatch.setitem(sys.modules, "src.explain", explain_stub)
    from transformers import AutoModelForSequenceClassification

    monkeypatch.setattr(AutoModelForSequenceClassification, "from_pretrained", forbid_live_shap)
    if missing_explanations:
        original_is_file = Path.is_file

        def is_file(path):
            if PROJECT_ROOT / "outputs/explanations" in path.parents:
                return False
            return original_is_file(path)

        monkeypatch.setattr(Path, "is_file", is_file)
    monkeypatch.chdir(PROJECT_ROOT)
    monkeypatch.setattr("sys.argv", ["streamlit_app.py"])
    config = yaml.safe_load((PROJECT_ROOT / "configs/demo.yaml").read_text(encoding="utf-8"))
    app = streamlit_testing.AppTest.from_file("app/streamlit_app.py", default_timeout=120).run()

    assert not app.exception
    assert app.title[0].value == config["app"]["title"]
    assert app.sidebar.selectbox
    assert app.sidebar.slider
    assert app.sidebar.text_area[0].value == ""
    assert app.sidebar.selectbox[0].options[0].startswith("s015 ↔ s016")
    assert [header.value for header in app.subheader[:2]] == ["BERTurk", "ELECTRA"]
    assert any("Pilot: 30 sentetik cümle" in caption.value for caption in app.caption)
    assert app.expander[0].label == "Tokenizer görünümü"
    assert len(app.table[0].value) == 2
    if missing_explanations:
        assert sum("pre-computed yok" in message.value for message in app.info) == 4
        assert not app.get("progress")
    else:
        expected_results = sum(
            (PROJECT_ROOT / config["explain"]["output_dir"] / model / f"{identifier}.json").is_file()
            for model in ("berturk", "electra")
            for identifier in ("s015", "s016")
        )
        assert len(app.get("progress")) == expected_results
