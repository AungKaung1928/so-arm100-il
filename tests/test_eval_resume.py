"""eval_policy.py splits the protocol into (physics, seed) units. The merged
result must equal the bench's own evaluate(), serial or parallel, fresh or
resumed from saved units."""
import json
import os

import numpy as np
import torch

import eval_policy as E
from so_arm100_sim.evaluate import evaluate

from so_arm100_il.data import Stats
from so_arm100_il.models import StateMLP
from so_arm100_il.policy import policy_factory_from_checkpoint, save_checkpoint

KEYS = ("success_rate", "success_std", "per_seed", "return_mean", "steps_mean",
        "first_success_p50", "first_success_p90", "seeds", "n_episodes")
PHYS = ("nominal", "heavy")


def _ckpt(tmp_path):
    torch.manual_seed(0)
    stats = Stats(np.zeros(15, np.float32), np.ones(15, np.float32),
                  np.zeros(6, np.float32), np.full(6, 0.3, np.float32))
    return save_checkpoint(os.path.join(tmp_path, "s.pt"), StateMLP(), stats, {})


def _same(a, b):
    for phys in PHYS:
        for k in KEYS:
            assert a[phys][k] == b[phys][k], (phys, k)


def test_units_merge_to_evaluate_and_resume(tmp_path):
    ckpt = _ckpt(tmp_path)
    factory, model = policy_factory_from_checkpoint(ckpt)
    kw = E.env_kwargs_for(model, 96, 128, episode_steps=6)
    ref = {p: evaluate(factory, "lift:red", n_episodes=2, seeds=(0, 1), physics=p, env_kwargs=kw)
           for p in PHYS}

    parts = os.path.join(tmp_path, "parts")
    serial = E.run_all(ckpt, "lift:red", PHYS, 2, 2, kw, parts=parts, log=lambda *_: None)
    _same(ref, serial)
    assert len(os.listdir(parts)) == 4

    os.remove(os.path.join(parts, "heavy_s1.json"))
    logs = []
    resumed = E.run_all(ckpt, "lift:red", PHYS, 2, 2, kw, parts=parts, log=logs.append)
    _same(ref, resumed)
    assert logs[0].startswith("resuming: 3 units")

    parallel = E.run_all(ckpt, "lift:red", PHYS, 2, 2, kw, jobs=2, log=lambda *_: None)
    _same(ref, parallel)


def test_first_seed_picks_the_same_units_as_the_bench(tmp_path):
    ckpt = _ckpt(tmp_path)
    factory, model = policy_factory_from_checkpoint(ckpt)
    kw = E.env_kwargs_for(model, 96, 128, episode_steps=6)
    ref = {p: evaluate(factory, "lift:red", n_episodes=2, seeds=(1, 2), physics=p, env_kwargs=kw) for p in PHYS}
    _same(ref, E.run_all(ckpt, "lift:red", PHYS, 2, 2, kw, log=lambda *_: None, first_seed=1))


def test_budget_stops_then_rerun_completes(tmp_path):
    ckpt = _ckpt(tmp_path)
    _, model = policy_factory_from_checkpoint(ckpt)
    kw = E.env_kwargs_for(model, 96, 128, episode_steps=6)
    parts = os.path.join(tmp_path, "parts")
    for jobs in (1, 2):
        assert E.run_all(ckpt, "lift:red", PHYS, 2, 2, kw, jobs=jobs, parts=parts,
                         log=lambda *_: None, budget_s=1e-9) is None
    full = E.run_all(ckpt, "lift:red", PHYS, 2, 2, kw, parts=parts, log=lambda *_: None)
    fresh = E.run_all(ckpt, "lift:red", PHYS, 2, 2, kw, log=lambda *_: None)
    _same(fresh, full)


def _unit(seed, successes):
    eps = [{"success": bool(s), "first_success": 5 if s else None, "return": 0.0, "steps": 10} for s in successes]
    return {"physics": "nominal", "seed": seed, "episodes": eps, "wall_s": 1.0}


def test_merged_rate_is_the_mean_of_the_seeds_with_the_sample_std():
    r = E.merge_units("lift:red", "nominal", 4, [_unit(2, [1, 1, 1, 0]), _unit(1, [1, 0, 0, 0])])
    assert r["seeds"] == [1, 2] and r["per_seed"] == [0.25, 0.75]
    assert r["success_rate"] == 0.5
    assert abs(r["success_std"] - 0.5 / 2 ** 0.5) < 1e-12          # divided by n - 1


def test_units_with_another_episode_count_are_run_again(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "run_unit", lambda ckpt, m, task, phys, seed, n, kw: _unit(seed, [1] * n))
    go = lambda n: E.run_all("x", "lift:red", ("nominal",), n, 1, {}, parts=str(tmp_path), log=lambda *_: None)
    go(2)
    assert go(3)["nominal"]["steps_mean"] == 10 and len(json.load(open(tmp_path / "nominal_s0.json"))["episodes"]) == 3


def test_printed_table_names_the_seeds_of_this_run(tmp_path, monkeypatch, capsys):
    ckpt = _ckpt(tmp_path)
    one = {"success_rate": 0.5, "success_std": 0.1, "per_seed": [0.4, 0.5, 0.5, 0.6]}
    monkeypatch.setattr(E, "run_all", lambda *a, **k: {"nominal": one})
    monkeypatch.setattr("sys.argv", ["eval_policy.py", "--ckpt", ckpt, "--seeds", "4", "--physics", "nominal"])
    E.main()
    out = capsys.readouterr().out
    assert "+- (4 seeds)" in out and "5 seeds" not in out
