"""The shadow-expert oracle: labels equal the expert's own actions when the
expert drives, and the expert keeps tracking when the learner drives."""
import numpy as np

from so_arm100_sim.env import ArmEnv
from so_arm100_sim.expert import ScriptedExpert

from so_arm100_il.shadow import shadow_rollout


class Zero:
    """A learner that never moves the commanded target (holds the pose)."""
    def reset(self):
        pass

    def act(self, obs):
        return obs["state"][:6]        # absolute mode: current joint angles = hold


def test_beta_one_labels_equal_expert_alone():
    env = ArmEnv("lift:red", obs_mode="proprio", action_mode="absolute", seed=0, episode_steps=12)
    ex = ScriptedExpert(env)
    # reference: expert alone
    env.reset(seed=7)
    ex.reset()
    ref = []
    for _ in range(12):
        a = ex.act()
        ref.append(a.copy())
        _, _, done, _ = env.step(a)
        if done:
            break
    ep, _, n_exp = shadow_rollout(env, Zero(), beta=1.0, rng=np.random.default_rng(0), seed=7, expert=ex)
    assert n_exp == len(ref) == len(ep)
    assert np.allclose(ep.action, np.stack(ref), atol=1e-9)
    assert ep.image is None and ep.state.shape == (len(ref), 15)


def test_beta_zero_executes_learner_but_labels_from_expert():
    env = ArmEnv("lift:red", obs_mode="proprio", action_mode="absolute", seed=0, episode_steps=10)
    ex = ScriptedExpert(env)
    ep, _, n_exp = shadow_rollout(env, Zero(), beta=0.0, rng=np.random.default_rng(0), seed=3, expert=ex)
    assert n_exp == 0 and len(ep) == 10
    # the arm held still (learner), so joint angles barely move ...
    assert np.abs(ep.state[-1, :6] - ep.state[0, :6]).max() < 0.05
    # ... while the expert's labels move toward the cube: they differ from the hold
    assert np.abs(ep.action - ep.state[:, :6]).max() > 0.05
    # and change over time, i.e. the expert's phase machine kept running
    assert np.abs(ep.action[-1] - ep.action[0]).max() > 0.05


def test_images_are_recorded_when_the_env_has_them():
    from so_arm100_sim import render
    import pytest
    if not render.available():
        pytest.skip("no GL")
    env = ArmEnv("reach:red", obs_mode="proprio", action_mode="absolute", seed=0, episode_steps=3,
                 image={"camera": "front", "height": 24, "width": 32})
    ep, _, _ = shadow_rollout(env, None, beta=1.0, rng=np.random.default_rng(0), seed=1)
    assert ep.image.shape == (3, 3, 24, 32) and ep.image.dtype == np.uint8
    env.close()


class Chunked:
    """A learner with the real run-time state of a chunked policy: one
    TemporalEnsembler step per act(). Its chunk says 'hold'."""
    def __init__(self, chunk=5):
        from so_arm100_il.models import TemporalEnsembler
        self.ens = TemporalEnsembler(chunk)

    def reset(self):
        self.ens.reset()

    def act(self, obs):
        import torch
        self.ens.step(torch.zeros(self.ens.chunk, 6))
        return obs["state"][:6]


def test_mixed_rollout_keeps_a_chunked_learner_in_step_with_the_env():
    """With 0 < beta < 1 the expert executes some steps. The learner's ensembler
    must still advance on those, or its overlapping chunks are read at the wrong
    offset for the rest of the episode."""
    env = ArmEnv("lift:red", obs_mode="proprio", action_mode="absolute", seed=0, episode_steps=20)
    learner = Chunked()
    ep, _, n_exp = shadow_rollout(env, learner, beta=0.5, rng=np.random.default_rng(0), seed=3,
                                  expert=ScriptedExpert(env))
    assert 0 < n_exp < len(ep)                 # a real mixture, both drove
    assert learner.ens.t == len(ep) == 20      # one ensembler step per env step
    # a second episode starts the clock again
    shadow_rollout(env, learner, beta=0.5, rng=np.random.default_rng(1), seed=4,
                   expert=ScriptedExpert(env))
    assert learner.ens.t == 20


def test_querying_the_learner_every_step_does_not_change_who_drives():
    """The expert/learner draw is one rng.random() per step whatever the learner
    does, so a stateless learner gets the same mixture and the same labels."""
    env = ArmEnv("lift:red", obs_mode="proprio", action_mode="absolute", seed=0, episode_steps=15)
    out = [shadow_rollout(env, Zero(), beta=0.5, rng=np.random.default_rng(5), seed=9,
                          expert=ScriptedExpert(env)) for _ in range(2)]
    assert out[0][2] == out[1][2] == int((np.random.default_rng(5).random(15) < 0.5).sum())
    assert np.array_equal(out[0][0].action, out[1][0].action)
    assert np.array_equal(out[0][0].state, out[1][0].state)


def test_saved_dagger_run_follows_the_beta_schedule_and_only_grows():
    """dagger.py: beta_i = beta0 * decay^i, and the aggregate never drops data."""
    import json, os
    d = json.load(open(os.path.join(os.path.dirname(__file__), "..", "runs", "dagger_image_lift.json")))
    a, iters = d["args"], d["iters"]
    assert len(iters) == a["iters"]
    for i, row in enumerate(iters):
        assert row["iter"] == i and abs(row["beta"] - a["beta0"] * a["beta_decay"] ** i) < 1e-12
    frames = [row["frames_total"] for row in iters]
    assert all(b > c for b, c in zip(frames[1:], frames))
