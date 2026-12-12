"""Verify paired sufficiency arithmetic using handwritten CSV data only."""

import csv
from io import StringIO
import json

import pytest

from scripts import faithfulness_suff_delta as delta
from src.faithfulness import bootstrap_ci


CSV = """source,model,id,k,mode,sufficiency_shap,sufficiency_random_mean
synthetic,berturk,s001,1,signed,0.2,0.5
synthetic,berturk,s002,1,signed,0.4,0.1
validation,electra,v001,2,abs,0.1,0.3
"""


def test_delta_parsing_and_math():
    groups = delta.read_deltas(StringIO(CSV))
    assert groups[("synthetic", "berturk", 1, "signed")] == pytest.approx([0.3, -0.3])
    assert groups[("validation", "electra", 2, "abs")] == pytest.approx([0.2])


def test_group_keys_and_bootstrap_shape():
    report = delta.summarize(delta.read_deltas(StringIO(CSV)))
    assert report["config"] == {"bootstrap_repeats": 1000, "seed": 42}
    assert set(report["groups"]) == {"synthetic|berturk|k=1|signed", "validation|electra|k=2|abs"}
    first = report["groups"]["synthetic|berturk|k=1|signed"]
    assert first["n_examples"] == 2
    assert first["delta_suff_mean"] == pytest.approx(0)
    assert first["delta_suff_ci95"] == bootstrap_ci([0.5 - 0.2, 0.1 - 0.4])
    for group in report["groups"].values():
        assert isinstance(group["delta_suff_ci95"], list)
        assert len(group["delta_suff_ci95"]) == 2
        assert group["delta_suff_ci95"][0] <= group["delta_suff_ci95"][1]


def test_cli_writes_both_outputs(tmp_path):
    source, csv_out, json_out = [tmp_path / name for name in ("faithfulness.csv", "delta.csv", "delta.json")]
    source.write_text(CSV, encoding="utf-8")
    report = delta.main([
        "--force-legacy",
        "--input", str(source), "--csv-out", str(csv_out), "--json-out", str(json_out),
        "--seed", "7", "--bootstrap-repeats", "37",
    ])
    assert source.read_text(encoding="utf-8") == CSV
    assert json.loads(json_out.read_text(encoding="utf-8")) == report
    assert report["config"] == {"seed": 7, "bootstrap_repeats": 37}
    with csv_out.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        assert reader.fieldnames == delta.FIELDS
    assert len(rows) == 2
    for row in rows:
        summary = report["groups"][f"{row['source']}|{row['model']}|k={row['k']}|{row['mode']}"]
        assert int(row["n_examples"]) == summary["n_examples"]
        assert float(row["delta_suff_mean"]) == summary["delta_suff_mean"]
        assert [float(row[name]) for name in ("delta_suff_ci_lo", "delta_suff_ci_hi")] == summary["delta_suff_ci95"]


def test_bootstrap_seed_is_stable():
    groups = {("synthetic", "berturk", 1, "signed"): [-0.7, 0.1, 0.3, 0.8]}
    first = delta.summarize(groups, seed=19, repeats=100)
    assert first == delta.summarize(groups, seed=19, repeats=100)


@pytest.mark.parametrize("row", [
    "synthetic,berturk,s003,1,signed,,0.5",
    "synthetic,berturk,s003,1,signed,NaN,0.5",
    "synthetic,berturk,s003,1,signed,0.1,inf",
    "synthetic,berturk,s003,1,signed,0.1,NaN",
    "synthetic,berturk,s003,1,signed,-1e308,1e308",
    ",berturk,s003,1,signed,0.1,0.5",
    "synthetic,berturk,s003,0,signed,0.1,0.5",
])
def test_incomplete_and_nonfinite_rows_are_dropped(row):
    assert delta.read_deltas(StringIO(CSV + row + "\n")) == delta.read_deltas(StringIO(CSV))


def test_empty_csv_and_missing_columns():
    header = CSV.splitlines()[0] + "\n"
    assert delta.summarize(delta.read_deltas(StringIO(header)))["groups"] == {}
    with pytest.raises(ValueError, match="columns"):
        delta.read_deltas(StringIO("source,model\nsynthetic,berturk\n"))


def test_cli_rejects_overlapping_paths_and_invalid_repeats(tmp_path):
    path = str(tmp_path / "same.csv")
    for arguments in (["--input", path, "--csv-out", path], ["--bootstrap-repeats", "0"]):
        with pytest.raises(SystemExit) as error:
            delta.main(["--force-legacy", *arguments])
        assert error.value.code == 2
