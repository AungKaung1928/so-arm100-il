"""kaggle/: resume and merge logic with fake training, fake evaluation and fake result files; the notebook builds."""
import ast
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "kaggle"))

import make_notebook
import merge_multiseed as M
import multiseed as R


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """run() with training and evaluation replaced; `calls` lists what really ran."""
    calls = []

    def train_one(eps, chunk, seed, a, ckpt):
        calls.append(("train", chunk, seed))
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        with open(ckpt, "w") as f:
            f.write(f"weights {chunk} {seed}")
        R.write_json(ckpt[:-3] + ".json", {"ckpt_sha256": R.sha256_file(ckpt), "data_sha256": "d", "wall_s": 1.0,
                                           "history": [{"train_l1": 0.9, "val_l1": 0.8}, {"train_l1": 0.1, "val_l1": 0.2}]})

    def run_unit(ckpt, m, task, phys, seed, episodes, kw):
        assert (m, task, phys) == (0.1, "lift:red", "nominal")
        calls.append(("eval", os.path.basename(ckpt)[:-3], seed))
        return {"physics": phys, "seed": seed, "wall_s": 1.0, "episodes": [{"success": seed == 1 or j % 2 == 0} for j in range(episodes)]}

    monkeypatch.setattr(R, "make_settings", lambda a: {"epochs": a.epochs})
    monkeypatch.setattr(R, "record", lambda out, demos: out)
    monkeypatch.setattr(R, "load_dataset", lambda *a: [])
    monkeypatch.setattr(R, "load_checkpoint", lambda p: (None, None, None))
    monkeypatch.setattr(R.E, "env_kwargs_for", lambda *a: {})
    monkeypatch.setattr(R, "train_one", train_one)
    monkeypatch.setattr(R.E, "run_unit", run_unit)
    out = str(tmp_path / "ms")

    def go(*extra):
        calls.clear()
        done = R.run(R.parse(["--out", out, "--train-seeds", "0", "1", "--eval-seeds", "1", "2", "--episodes", "2", *extra]),
                     log=lambda *_: None)
        return done, list(calls)
    return go, out


def test_full_run_then_nothing_left(fake):
    go, out = fake
    done, calls = go()
    assert done and len(calls) == 4 + 8
    r = R.read_json(f"{out}/results/c20_s1.json")
    assert (r["chunk"], r["train_seed"], r["success"], r["per_eval_seed"]) == (20, 1, 0.75, [1.0, 0.5])
    assert (r["train_l1"], r["val_l1"]) == (0.1, 0.2)             # the last epoch
    assert go() == (True, [])


def test_no_budget_starts_nothing(fake):
    go, _ = fake
    assert go("--budget-h", "0") == (False, [])


def test_killed_run_repeats_only_what_is_missing(fake):
    go, out = fake
    go()
    os.remove(f"{out}/parts/c1_s0_e2.json")                     # killed before this unit was written
    os.remove(f"{out}/results/c1_s0.json")
    open(f"{out}/parts/c1_s0_e2.json.tmp", "w").close()         # and in the middle of writing
    assert go() == (True, [("eval", "c1_s0", 2)])


def test_unfinished_checkpoint_is_trained_and_evaluated_again(fake):
    go, out = fake
    go()
    with open(f"{out}/ckpt/c20_s0.pt", "w") as f:
        f.write("half a file")
    os.remove(f"{out}/parts/c20_s0_e1.json")
    done, calls = go()
    assert done and calls == [("train", 20, 0), ("eval", "c20_s0", 1)]


def test_parts_of_another_checkpoint_are_not_reused(fake):
    go, out = fake
    go()
    p = R.read_json(f"{out}/parts/c1_s1_e1.json")
    R.write_json(f"{out}/parts/c1_s1_e1.json", {**p, "ckpt_sha256": "other"})
    assert go() == (True, [("eval", "c1_s1", 1)])


def test_other_settings_and_eval_seed_0_are_refused(fake):
    go, _ = fake
    go()
    with pytest.raises(SystemExit, match="epochs"):
        go("--epochs", "5")
    with pytest.raises(SystemExit):
        R.parse(["--eval-seeds", "0", "1"])


def _results(folder, table):
    os.makedirs(folder, exist_ok=True)
    for chunk, values in table.items():
        for s, v in enumerate(values):
            r = {"chunk": chunk, "train_seed": s, "success": v, "settings": {"epochs": 30}, "data_sha256": "d"}
            with open(f"{folder}/c{chunk}_s{s}.json", "w") as f:
                json.dump(r, f)


def test_merge_table_and_decision(tmp_path):
    _results(tmp_path, {1: [0.0, 0.1, 0.0, 0.1], 20: [0.8, 0.2, 0.7, 0.3]})
    m = M.merge(M.load(tmp_path), range(4))
    one, twenty = m["arms"]
    assert one["mean"] == pytest.approx(0.05) and twenty["mean"] == pytest.approx(0.5)
    assert (one["runs_under_0.4"], twenty["runs_under_0.4"]) == (4, 2)
    assert twenty["share_ci95"] == pytest.approx([0.150, 0.850], abs=1e-3)      # Wilson, 2 of 4
    lo, hi = m["difference"]["ci95"]
    assert m["difference"]["mean"] == pytest.approx(0.45) and 0.1 <= lo < 0.45 < hi <= 0.8
    assert m["decision"].startswith("chunking helps in this setup")
    assert "| 20 | 4 | 0.50 |" in M.table(m) and "2 of 4" in M.table(m)


def test_a_run_at_exactly_the_limit_is_not_under_it(tmp_path):
    _results(tmp_path, {1: [0.0, 0.1], 20: [0.4, 0.39]})
    assert M.merge(M.load(tmp_path), range(2))["arms"][1]["runs_under_0.4"] == 1


def test_train_one_trains_the_chunk_and_seed_it_was_asked_for(monkeypatch, tmp_path):
    asked = []

    def train(eps, kind, **kw):
        asked.append((kind, kw["chunk"], kw["seed"], kw["epochs"]))
        return None, None, []

    monkeypatch.setattr(R, "train", train)
    monkeypatch.setattr(R, "save_checkpoint", lambda path, *a: open(path, "w").close())
    a = R.parse(["--epochs", "7"])
    for chunk, seed in ((1, 3), (20, 5)):
        R.train_one([], chunk, seed, a, str(tmp_path / "ckpt" / f"c{chunk}_s{seed}.pt"))
    assert asked == [("act", 1, 3, 7), ("act", 20, 5, 7)]


def test_merge_uses_complete_pairs_and_gives_no_early_decision(tmp_path):
    _results(tmp_path, {1: [0.0, 0.1, 0.0], 20: [0.8, 0.9]})
    m = M.merge(M.load(tmp_path), range(4))
    assert m["seeds"] == [0, 1] and m["missing"] == ["c20_s2", "c1_s3", "c20_s3"]
    assert m["decision"] is None and "INCOMPLETE" in M.table(m)


def test_merge_refuses_runs_with_other_settings_or_data(tmp_path):
    for key, value in (("settings", {"epochs": 5}), ("data_sha256", "other")):
        _results(tmp_path, {1: [0.0], 20: [0.5]})
        p = tmp_path / "c20_s0.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), key: value}))
        with pytest.raises(SystemExit, match=key):
            M.load(tmp_path)


@pytest.mark.parametrize("lo, hi, start", [(0.11, 0.5, "chunking helps in this setup"), (0.05, 0.5, "chunking helps, the size"),
                                           (-0.1, 0.2, "no difference"), (-0.3, -0.1, "chunking hurts")])
def test_decision_rule(lo, hi, start):
    assert M.decide(lo, hi).startswith(start)


def test_at_least_is_rounded_down():
    assert M.decide(0.2456, 0.5).endswith("at least 0.24")
    assert M.decide(0.29, 0.5).endswith("at least 0.29")


def test_notebook_is_built_from_the_script_and_pins_this_code():
    with open(os.path.join(ROOT, "kaggle", "multiseed.ipynb")) as f:
        nb = json.load(f)
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    rev = next(line.split()[-1] for c in code for line in c.splitlines() if line.startswith("git checkout"))
    assert nb == make_notebook.build(rev)
    for c in code:
        if not c.startswith("%%bash"):
            ast.parse(c)
    git = lambda *a: subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True)
    if git("cat-file", "-e", rev).returncode:
        pytest.skip(f"no git history with {rev} here (shallow clone)")
    changed = git("diff", "--name-only", rev, "--", "so_arm100_il", "eval_policy.py", "requirements.txt", "kaggle/multiseed.py",
                  "kaggle/merge_multiseed.py", "kaggle/gl_check.py").stdout.split()
    assert not changed, f"{changed} changed since the notebook's commit: run kaggle/make_notebook.py --rev <new commit>"


def test_part_notebook_trains_only_its_seeds_and_checks_the_demonstrations():
    code = ["".join(c["source"]) for c in make_notebook.build("abc", [8, 9])["cells"] if c["cell_type"] == "code"]
    assert code[0].startswith("TRAIN_SEEDS = [8, 9]\n") and "*map(str, TRAIN_SEEDS)" in code[-1]
    check = next(c for c in code if make_notebook.DATA_SHA256 in c)
    assert code.index(check) < len(code) - 1                    # before the training cell
    assert not [c for c in code if "_HERE" in c]


def test_the_expected_demonstrations_are_the_laptops():
    data = os.path.join(ROOT, "data", "lift_red")
    if not os.path.isdir(data):
        pytest.skip("the demonstrations are not in git")
    assert R.data_sha256(R.load_dataset(data, R.REPO_ID)) == make_notebook.DATA_SHA256
