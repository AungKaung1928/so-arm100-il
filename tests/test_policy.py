"""LearnedPolicy: the checkpoint's statistics are applied on the way in and out,
chunks are ensembled at the right offset, and an episode starts clean."""
import numpy as np
import pytest
import torch

from so_arm100_il.data import Stats
from so_arm100_il.models import TemporalEnsembler, build
from so_arm100_il.policy import LearnedPolicy, load_checkpoint, policy_factory_from_checkpoint, save_checkpoint


class Echo(torch.nn.Module):
    """Returns the first 6 entries of the (normalised) state as a chunk-1 action."""
    kind, chunk, needs_image = "echo", 1, False

    def forward(self, state, image=None):
        return state[:, :6].unsqueeze(1)


class Ramp(torch.nn.Module):
    """Chunk of k whose entry j is state[0] + j: a prediction that names its own
    issue time (state[0]) and offset (j)."""
    kind, needs_image = "ramp", False

    def __init__(self, chunk):
        super().__init__()
        self.chunk = chunk

    def forward(self, state, image=None):
        j = torch.arange(self.chunk, dtype=torch.float32).view(1, -1, 1)
        return (state[:, :1].unsqueeze(1) + j).expand(-1, -1, 6)


def _stats(seed=0):
    r = np.random.default_rng(seed)
    return Stats(r.normal(size=15).astype(np.float32), r.uniform(0.5, 2, 15).astype(np.float32),
                 r.normal(size=6).astype(np.float32), r.uniform(0.5, 2, 6).astype(np.float32))


IDENTITY = Stats(np.zeros(15, np.float32), np.ones(15, np.float32),
                 np.zeros(6, np.float32), np.ones(6, np.float32))


def test_act_normalises_the_state_and_denormalises_the_action():
    st = _stats()
    state = np.random.default_rng(1).normal(size=15).astype(np.float32)
    a = LearnedPolicy(Echo(), st).act({"state": state})
    want = (state[:6] - st.state_mean[:6]) / st.state_std[:6] * st.action_std + st.action_mean
    assert a.shape == (6,) and a.dtype == np.float32
    assert np.allclose(a, want, atol=1e-5)


def test_chunks_are_read_at_their_own_offset():
    """The chunk issued at step t0 says (t0 + j) for step t0 + j, so every chunk in
    the buffer agrees on the action for step t and the ensemble must return t."""
    pol = LearnedPolicy(Ramp(4), IDENTITY, ensemble_m=0.1)
    pol.reset()
    for t in range(10):
        a = pol.act({"state": np.full(15, t, np.float32)})
        assert np.allclose(a, t, atol=1e-5), (t, a)


def test_ensemble_weights_the_newest_chunk_most():
    ens = TemporalEnsembler(chunk=3, m=0.5)
    w = ens.weights(3)
    assert w[0] > w[1] > w[2]                      # index 0 is the newest chunk
    ens.step(torch.zeros(3, 6))                    # old chunk: 0 everywhere
    a = ens.step(torch.ones(3, 6))                 # new chunk: 1 everywhere
    assert torch.all(a > 0.5) and torch.all(a < 1.0)


def test_reset_drops_the_previous_episode():
    pol = LearnedPolicy(Ramp(4), IDENTITY, ensemble_m=0.0)
    pol.reset()
    for t in range(3):
        pol.act({"state": np.full(15, t, np.float32)})
    pol.reset()
    # first step of a new episode: only the new chunk, nothing left from the old one
    assert np.allclose(pol.act({"state": np.full(15, 50.0, np.float32)}), 50.0)
    assert pol.ens.t == 1 and len(pol.ens._preds) == 1


def test_image_policy_without_an_image_is_an_error():
    pol = LearnedPolicy(build("image", keypoints=4), IDENTITY)
    with pytest.raises(KeyError, match="image"):
        pol.act({"state": np.zeros(15, np.float32)})


def test_checkpoint_gives_the_same_action(tmp_path):
    torch.manual_seed(0)
    model, st = build("state"), _stats(3)
    p = save_checkpoint(str(tmp_path / "s.pt"), model, st, {"note": 1})
    m2, st2, cfg = load_checkpoint(p)
    obs = {"state": np.random.default_rng(2).normal(size=15).astype(np.float32)}
    assert cfg == {"note": 1} and not m2.training
    assert np.array_equal(LearnedPolicy(model, st).act(obs), LearnedPolicy(m2, st2).act(obs))


def test_factory_passes_the_ensemble_weight(tmp_path):
    kw = {"chunk": 3, "keypoints": 4, "d_model": 32, "ff": 64}
    model = build("act", **kw)
    model.init_kwargs = kw
    p = save_checkpoint(str(tmp_path / "a.pt"), model, IDENTITY, {})
    assert [policy_factory_from_checkpoint(p, m)[0](None).ens.m for m in (0.0, 0.7)] == [0.0, 0.7]
