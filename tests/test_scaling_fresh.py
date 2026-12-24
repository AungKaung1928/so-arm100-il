"""The ACTLite scaling curve on fresh scenes: README.md and docs/DETAILS.md carry exactly what
scripts/scaling_fresh_table.py builds from the run files. The sizes 10 to 100 are checked once
runs/scaling_act_fresh_small.json exists; scaling.py writes it when all 24 rows are done."""
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("scaling_fresh_table", os.path.join(ROOT, "scripts", "scaling_fresh_table.py"))
t = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t)
SMALL = os.path.join(ROOT, "runs", "scaling_act_fresh_small.json")


def _read(*parts):
    with open(os.path.join(ROOT, *parts)) as f:
        return f.read()


def test_table_row_of_size_200_equals_the_published_comparison():
    """The table builder on the one size that is already published (runs/scaling_act_fresh.json)."""
    old, new = t.load("scaling_act.json"), t.load("scaling_act_fresh.json")
    (row,) = t.table(old, new, sizes=(200,))[2:]
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[0] == "200" and cells[4] == " / ".join(f"{new[200][s]['success']:.2f}" for s in range(6))
    assert f"| mean ± sd | {cells[1]} | {cells[2]} | {cells[3]} |" in _read("docs", "DETAILS.md")


def test_whole_curve_on_fresh_scenes():
    if not os.path.exists(SMALL):
        pytest.skip("runs/scaling_act_fresh_small.json is not written yet: the fresh-scene run of sizes 10 to 100 "
                    "is still going (finished rows: runs/scaling_act_fresh_small.rows.jsonl)")
    old, new = t.load("scaling_act.json"), t.fresh_rows()
    for n in t.SIZES:
        assert sorted(new[n]) == sorted(old[n]) == list(range(6)), n
        for s, r in new[n].items():
            assert r["first_eval_seed"] == 1 and "first_eval_seed" not in old[n][s]
            assert r["val_l1"] == old[n][s]["val_l1"], (n, s)   # same network, only the scenes differ
    details, readme = _read("docs", "DETAILS.md"), _read("README.md")
    lines = details.splitlines()
    head = lines.index(t.HEAD)
    assert lines[head:head + 7] == t.table(old, new)
    assert t.sentence(old, new) in readme.splitlines()
    # the sentences that said the small sizes were still open are gone
    for stale in ("Sizes 10 to 100 are not re-run", "only `act` at size 200 has been re-run on fresh ones",
                  "the other cells were not."):
        assert stale not in details, stale
    assert "only its last point, 200 demonstrations, has been re-run" not in readme
