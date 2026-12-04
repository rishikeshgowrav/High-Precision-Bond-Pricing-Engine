"""End-to-end run on the sample data."""
import csv
import hashlib
import json
import shutil

from bondengine import pipeline
from bondengine.conventions.calendar import data_dir


def test_pipeline_is_reproducible_and_independent_of_input_order(tmp_path):
    first = pipeline.run(data_dir(), tmp_path / "out")
    assert hashlib.sha256((tmp_path / "out" / "prices.csv").read_bytes()).hexdigest() == first.output_sha256

    shuffled = tmp_path / "data"
    shutil.copytree(data_dir(), shuffled)
    bonds = json.loads((shuffled / "sample_bonds.json").read_text())
    (shuffled / "sample_bonds.json").write_text(json.dumps(bonds[::-1]))
    for name in ("sample_rfqs.csv",):
        header, *rows = (shuffled / name).read_text().splitlines()
        (shuffled / name).write_text("\n".join([header, *rows[::-1]]) + "\n")
    assert pipeline.run(shuffled).output_sha256 == first.output_sha256


def test_pipeline_rejects_every_planted_bad_row(tmp_path):
    result = pipeline.run(data_dir(), tmp_path)
    reasons = " | ".join(r.reason for r in result.rejections)
    for expected in ("crossed", "stale", "not finite", "after the snapshot", "isoformat", "positive", "outlier"):
        assert expected in reasons.lower()
    rows = list(csv.DictReader((tmp_path / "prices.csv").open()))
    assert len(rows) == len(json.loads((data_dir() / "sample_bonds.json").read_text()))
    assert {r["price_source"] for r in rows} == {"market", "model"}
    assert result.parity_price < 1e-9
    assert all(float(r["ytw"]) <= float(r["ytm"]) for r in rows)
