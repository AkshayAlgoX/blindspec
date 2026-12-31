"""Offline regression checks for the public explorer and diagnostic sample."""
import json
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import build_phase1 as build


def test_public_dashboard_matches_frozen_logs(monkeypatch, tmp_path):
    tasks = build.records()
    (tmp_path / "bench").mkdir()
    template = "bench/dashboard.template.html"
    (tmp_path / template).write_bytes((ROOT / template).read_bytes())
    video = "docs/blindspec-demo.mp4"
    (tmp_path / "docs").mkdir()
    (tmp_path / video).write_bytes((ROOT / video).read_bytes())
    monkeypatch.setattr(build, "ROOT", tmp_path)
    build.dashboard(tasks)
    page = (tmp_path / "docs/index.html").read_text(encoding="utf8")
    assert page == (ROOT / "docs/index.html").read_text(encoding="utf8")
    with ZipFile(ROOT / "docs/blindspec-explorer.zip") as bundle:
        assert bundle.namelist() == ["index.html", "blindspec-demo.mp4"]
        assert bundle.read("blindspec-demo.mp4") == (ROOT / video).read_bytes()
        assert bundle.read("index.html").decode() == page
    rows, _ = json.JSONDecoder().raw_decode(page.split("const data=", 1)[1])
    assert len(rows) == 100
    for row in rows:
        assert set(row) == {"id", "repo", "lang", *build.PAIRS}
        for parent, child in build.PAIRS.items():
            if (row["id"], parent) in build.EXAMPLES:
                evidence = row[parent][7]
                source = tasks[row["id"]][parent]
                assert evidence["test"] == source["test_code"]
                assert evidence["buggy"] == source["buggy_out"]
                assert evidence["fixed"] == source["fixed_out"]
                assert evidence["excerpt"].splitlines()[-1] in evidence["buggy"]
            else:
                assert len(row[parent]) == 7
            for i, cond in enumerate((parent, child)):
                r = tasks[row["id"]][cond]
                expected = ("X" if r["eval_status"] != "ok" else "H" if r["f2p_catch"]
                            else "F" if r["p2f_false_positive"] else "P")
                assert row[parent][i] == expected


def test_review_sample_is_balanced_and_order_independent():
    tasks = build.records()
    pairs = build.sample(tasks)
    assert pairs == build.sample(dict(reversed(tasks.items())))
    assert len({iid for iid, _ in pairs}) == 10
    strata = {(tasks[i][c]["language"], c, build.outcome(tasks[i][c])) for i, c in pairs}
    assert len(pairs) == len(strata) == 12
