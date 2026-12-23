"""scaling.py: the saved per-seed rows give the saved summary and the README
table, and a rerun skips every (size, seed) row already on disk."""
import importlib.util
import json
import os

import numpy as np
import pytest

from _fresh import ms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("scaling", os.path.join(ROOT, "scaling.py"))
scaling = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scaling)

KINDS = ("state", "image", "act")


def _saved(kind):
    return json.load(open(os.path.join(ROOT, "runs", f"scaling_{kind}.json")))


@pytest.mark.parametrize("kind", KINDS)
def test_summary_recomputes_from_rows(kind):
    d = _saved(kind)
    assert scaling.summarise(d["rows"]) == d["summary"]


def test_readme_table_matches_saved_runs():
    lines = open(os.path.join(ROOT, "docs", "DETAILS.md")).read().splitlines()
    head = lines.index("| episodes | `state` | `image` | `act` |")
    table = lines[head + 2:head + 7]
    sums = {k: {s["size"]: s for s in _saved(k)["summary"]} for k in KINDS}
    expect = [f"| {n} | " + " | ".join(f"{sums[k][n]['mean']:.2f} ± {sums[k][n]['std']:.2f}" for k in KINDS) + " |"
              for n in (10, 25, 50, 100, 200)]
    assert table == expect


def test_rerun_skips_rows_already_on_disk(tmp_path, monkeypatch):
    rows = [{"size": s, "seed": k, "success": 0.5} for s in (10, 25) for k in range(2)]
    path = tmp_path / "x.rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(scaling, "train", lambda *a, **k: pytest.fail("retrained a finished row"))
    out = scaling.run(list(range(30)), "state", [10, 25], 2, "lift", 1, 1, 1, {}, 1,
                      log=lambda *_: None, rows_path=str(path))
    assert out == rows
    # one missing row is the only one trained
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]))
    called = []
    monkeypatch.setattr(scaling, "train", lambda subset, kind, **k: called.append((len(subset), k["seed"])) or 1 / 0)
    with pytest.raises(ZeroDivisionError):
        scaling.run(list(range(30)), "state", [10, 25], 2, "lift", 1, 1, 1, {}, 1,
                    log=lambda *_: None, rows_path=str(path))
    assert called == [(25, 1)]
    # the same rows were scored on evaluation seed 0: with another first seed none of them counts
    called.clear()
    with pytest.raises(ZeroDivisionError):
        scaling.run(list(range(30)), "state", [10, 25], 2, "lift", 1, 1, 1, {}, 1,
                    log=lambda *_: None, rows_path=str(path), first_eval_seed=1)
    assert called == [(10, 0)]


def _rows(kind):
    return {(r["size"], r["seed"]): r["success"] for r in _saved(kind)["rows"]}


def test_readme_per_seed_table_matches_saved_rows():
    readme = open(os.path.join(ROOT, "docs", "DETAILS.md")).read()
    lines = readme.splitlines()
    head = lines.index("| episodes | `image` (0 / 1 / 2) | `act` (0 / 1 / 2 / 3 / 4 / 5) |")
    image, act = _rows("image"), _rows("act")
    expect = [f"| {n} | " + " / ".join(f"{image[n, s]:.2f}" for s in range(3)) + " | "
              + " / ".join(f"{act[n, s]:.2f}" for s in range(6)) + " |" for n in (10, 25, 50, 100, 200)]
    assert lines[head + 2:head + 7] == expect
    # summary row: the 200-episode ACT seeds split into a high and a low group of three
    top = sorted((act[200, s] for s in range(6)), reverse=True)
    split = " / ".join(f"{x:.2f}" for x in top[:3]) + " vs " + " / ".join(f"{x:.2f}" for x in top[3:])
    assert f"seeds {split} |" in readme


def test_results_summary_rows_match_saved_runs():
    readme = open(os.path.join(ROOT, "docs", "DETAILS.md")).read()
    for kind, label in (("act", "`ACTLite`"), ("image", "`ImagePolicy`"), ("state", "`StateMLP`")):
        s = {r["size"]: r for r in _saved(kind)["summary"]}[200]
        row = f"| {label}, scaling curve, 200 episodes | lift success, nominal | {s['mean']:.2f} ± {s['std']:.2f} |"
        assert row in readme, row
        if kind != "state":
            assert f"{row} {s['n']} training seeds × {_saved(kind)['args']['eval_n']} ep" in readme, kind


def test_key_points_scaling_numbers_match_saved_runs():
    text = " ".join(open(os.path.join(ROOT, "docs", "DETAILS.md")).read().split())
    img, act = _saved("image"), _saved("act")
    l1 = {n: sum(r["val_l1"] for r in img["rows"] if r["size"] == n) / sum(r["size"] == n for r in img["rows"])
          for n in (10, 200)}
    means = [s["mean"] for s in img["summary"]]
    s = (f"falls fivefold from 10 to 200 episodes ({l1[10]:.3f} to {l1[200]:.3f}) "
         f"while its success stays between {min(means):.2f} and {max(means):.2f}")
    assert s in text, s
    climb = ", ".join(f"{x['mean']:.2f}" for x in act["summary"])
    assert f"ACT's mean climbs {climb} and has not levelled off" in text, climb
    top = sorted((r["success"] for r in act["rows"] if r["size"] == 200), reverse=True)
    assert len(top) == 6
    hi, lo = " / ".join(f"{x:.2f}" for x in top[:3]), " / ".join(f"{x:.2f}" for x in top[3:])
    assert f"six seeds split into {hi} and {lo} with nothing between" in text, (hi, lo)
    assert f"split into two groups: {hi.replace(' /', ',')} and {lo.replace(' /', ',')}, with nothing between {top[3]:.2f} and {top[2]:.2f}" in text


def test_val_l1_orders_seed_groups_at_200_not_50():
    text = " ".join(open(os.path.join(ROOT, "docs", "DETAILS.md")).read().split())
    rows = _saved("act")["rows"]

    def ordered(n):
        r = sorted((x for x in rows if x["size"] == n), key=lambda x: -x["success"])
        return max(x["val_l1"] for x in r[:3]) < min(x["val_l1"] for x in r[3:])

    assert ordered(200) and not ordered(50)
    r50 = sorted((x for x in rows if x["size"] == 50), key=lambda x: x["seed"])[:3]
    s = (" / ".join(f"{x['val_l1']:.3f}" for x in r50) + " against success "
         + " / ".join(f"{x['success']:.2f}" for x in r50))
    assert f"ordered the two groups at 200 episodes but not at 50 (L1 {s})" in text, s


def test_scaling_story_paragraph_matches_saved_runs():
    text = " ".join(open(os.path.join(ROOT, "docs", "DETAILS.md")).read().split())
    img = {s["size"]: s for s in _saved("image")["summary"]}
    act = {s["size"]: s for s in _saved("act")["summary"]}
    bc = json.load(open(os.path.join(ROOT, "runs", "eval_bc_image_lift.json")))["results"]["nominal"]
    s = (f"The 200-episode cell ({img[200]['mean']:.2f} ± {img[200]['std']:.2f}) agrees with the 100 × 4 "
         f"evaluation of the 30-epoch model ({ms(bc)})")
    assert s in text, s
    rise = ", ".join(f"{act[n]['mean']:.2f}" for n in (10, 25, 50, 100, 200))
    assert f"The mean rises {rise}." in text, rise
    s3 = {r["size"]: r["success"] for r in _saved("act")["rows"] if r["seed"] == 3}
    assert f"seed 3 drops from {s3[100]:.2f} to {s3[200]:.2f} between 100 and 200" in text
    assert f"so an sd of {act[50]['std']:.2f} there" in text


def test_figure_goes_next_to_out_and_leaves_the_committed_one_alone():
    assert scaling.figure_path("state", "") == "out/scaling_state.png"
    assert scaling.figure_path("state", "", smoke=True) == "out/scaling_state_smoke.png"
    assert scaling.figure_path("state", "runs/trial/x.json") == "runs/trial/x.png"


def test_same_networks_on_fresh_scenes():
    old = {r["seed"]: r for r in _saved("act")["rows"] if r["size"] == 200}
    with open(os.path.join(ROOT, "runs", "scaling_act_fresh.json")) as f:
        d = json.load(f)
    new = {r["seed"]: r for r in d["rows"]}
    assert sorted(new) == sorted(old) == list(range(6)) and d["args"]["first_eval_seed"] == 1
    text = open(os.path.join(ROOT, "docs", "DETAILS.md")).read()
    for s, r in new.items():
        assert r["val_l1"] == old[s]["val_l1"]          # same training, so only the scenes differ
        a, b = old[s]["success"], r["success"]
        assert f"| {s} | {a:.2f} | {b:.2f} | {b - a:+.2f} |" in text
    a, b = ([r["success"] for r in x.values()] for x in (old, new))
    assert (f"| mean ± sd | {np.mean(a):.2f} ± {np.std(a, ddof=1):.2f} | {np.mean(b):.2f} ± {np.std(b, ddof=1):.2f} | "
            f"{np.mean(b) - np.mean(a):+.2f} |") in text
    readme = open(os.path.join(ROOT, "README.md")).read()
    assert f"spans {min(b):.2f} to {max(b):.2f} across 6 training seeds on fresh scenes, mean {np.mean(b):.2f}" in readme
