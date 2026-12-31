"""Build the offline explorer and a separate, blinded reviewer packet from frozen v1."""
import argparse
import csv
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "bench/gha_final/logs/merged/all_records.jsonl"
PAIRS = {"C1": "C4_c1", "C2": "C4_unit", "C3": "C4_prop"}
SEED = "BlindSpec/v1.1/diagnostic/01"
EXAMPLES = {
    ("sympy__sympy-13877", "C2"): ([12, 15, 16], "NameError: name 'S' is not defined"),
    ("django__django-13670", "C2"): ([10], "AssertionError: assert '3' == '23'"),
    ("pallets__flask-5014", "C3"): ([10, 11], "Failed: DID NOT RAISE <class 'ValueError'>"),
}


def records():
    tasks = defaultdict(dict)
    for line in LOG.read_text(encoding="utf-8-sig").splitlines():
        r = json.loads(line)
        group = tasks[r["instance_id"]]
        assert r["condition"] not in group
        group[r["condition"]] = r
    assert len(tasks) == 100
    assert all(set(t) == set(PAIRS) | set(PAIRS.values()) for t in tasks.values())
    return dict(sorted(tasks.items()))


def outcome(r):
    if r["eval_status"] != "ok":
        return "X"
    if r["fixed_status"] == "fail":
        return "F"
    return "H" if r["buggy_status"] == "fail" else "P"


def digest(s):
    return hashlib.sha256((SEED + "/" + s).encode()).hexdigest()


def sample(tasks):
    """One per parent x language x H/F stratum, then permute independently."""
    groups = defaultdict(list)
    for iid, t in tasks.items():
        for c in PAIRS:
            r = t[c]
            if outcome(r) in ("H", "F"):
                groups[c, r["language"], outcome(r)].append((iid, c))
    assert len(groups) == 12
    selected = [min(g, key=lambda k: digest("pick/" + "/".join(k))) for g in groups.values()]
    return sorted(selected, key=lambda k: digest("order/" + "/".join(k)))


def render(template, output, data):
    text = (ROOT / "bench" / template).read_text(encoding="utf8")
    assert text.count("/*DATA*/") == 1
    safe = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", r"\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text.replace("/*DATA*/", safe), encoding="utf8", newline="\n")


def packet(tasks):
    local = ROOT / "bench/logs/review"
    issues = {}
    for lang in ("python", "typescript"):
        for line in (ROOT / f"bench/data/{lang}_slice.jsonl").read_text(encoding="utf8").splitlines():
            item = json.loads(line)
            issues[item["instance_id"]] = item["problem_statement"]
    rows, key = [], []
    for n, (iid, c) in enumerate(sample(tasks), 1):
        r = tasks[iid][c]
        code = f"R{n:02}"
        key.append([code, iid, c, outcome(r)])
        rows.append(dict(id=code, repo=r["repo"], issue=issues[iid], test=r["test_code"],
                         trace=re.sub(r"\x1b\[[0-9;]*m", "", r["buggy_out"])))
    render("review.template.html", local / "review.html", rows)
    with (local / "private-key.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "instance", "generator", "outcome"])
        writer.writerows(key)


def dashboard(tasks):
    rows = []
    for iid, t in tasks.items():
        row = dict(id=iid, repo=t["C1"]["repo"], lang=t["C1"]["language"])
        for c, child in PAIRS.items():
            p, q = t[c], t[child]
            assert (outcome(p) == "X") == (outcome(q) == "X")
            row[c] = [outcome(p), outcome(q), p["buggy_status"], p["fixed_status"],
                      p["repair_attempts"], len(q["judge_details"]), q["n_confirmed_tests"]]
            if (iid, c) in EXAMPLES:
                numbers, failure = EXAMPLES[iid, c]
                assert failure in p["buggy_out"]
                lines = p["test_code"].splitlines()
                excerpt = [f"{n:2}   {lines[n-1].split('  #')[0].strip()}" for n in numbers]
                row[c].append({"excerpt": "\n".join(excerpt) + "\n\n" + failure,
                               "test": p["test_code"], "buggy": p["buggy_out"],
                               "fixed": p["fixed_out"]})
        rows.append(row)
    with (LOG.parents[2] / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        for s in csv.DictReader(f):
            subset = [r for r in rows if s["language"] in ("all", r["lang"])
                      and s["repo"] in ("all", r["repo"])]
            c, idx = next((p, k) for p, q in PAIRS.items() for k, name in enumerate((p, q))
                          if s["condition"] == name or s["condition"].startswith(name + "_"))
            values = [r[c][idx] for r in subset if r[c][idx] != "X"]
            assert len(values) == int(s["n_evaluated"]) and len(subset) == int(s["n_tasks"])
            if values:
                for mark, metric in [("H", "f2p_rate"), ("F", "p2f_rate")]:
                    assert f"{values.count(mark)/len(values):.4f}" == s[metric]
    page = ROOT / "docs/index.html"
    render("dashboard.template.html", page, rows)
    # GitHub serves raw HTML as text. Offer a reproducible download for offline use.
    with zipfile.ZipFile(page.with_name("blindspec-explorer.zip"), "w") as archive:
        for asset in (page, page.with_name("blindspec-demo.mp4")):
            archive.writestr(zipfile.ZipInfo(asset.name), asset.read_bytes(), zipfile.ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", action="store_true", help="build private packet instead")
    (packet if parser.parse_args().review else dashboard)(records())
