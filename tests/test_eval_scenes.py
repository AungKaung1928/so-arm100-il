"""The scenes a policy is evaluated on are not the scenes it was trained on."""
import json
import os
import re

import numpy as np

from so_arm100_sim.env import ArmEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _episode_seeds(first, n_seeds=5, episodes=100):
    return {s * 10_007 + j for s in range(first, first + n_seeds) for j in range(episodes)}


def _default(script, flag):
    src = open(os.path.join(ROOT, script)).read()
    return int(re.search(rf'"{flag}", type=int, default=(\d+)', src)[1])


def test_a_scene_depends_on_the_episode_seed_only():
    """Why reusing an episode seed is a leak: another env seed resets to the same scene."""
    a, b = (ArmEnv("lift:red", obs_mode="state", action_mode="absolute", seed=s) for s in (0, 3))
    assert np.array_equal(a.reset(seed=17)["state"], b.reset(seed=17)["state"])
    assert not np.array_equal(a.reset(seed=17)["state"], b.reset(seed=18)["state"])


def test_default_eval_seeds_never_reset_to_a_demonstration_scene():
    # the recorder's attempt k resets with seed k (record.py, --seed 0)
    log = json.load(open(os.path.join(ROOT, "runs", "recording_log_lift_red.json")))
    demos = set(range(log["tasks"]["lift:red"]["attempts"]))
    for script, flag in (("eval_policy.py", "--first-seed"), ("scaling.py", "--first-eval-seed")):
        assert not demos & _episode_seeds(_default(script, flag)), script
    assert "seeds=tuple(range(1, 1 + a.final_seeds))" in open(os.path.join(ROOT, "dagger.py")).read()
    # and the check can fail: seed 0, the first default, replays a demonstration scene every time
    assert _episode_seeds(0, n_seeds=1) <= demos
