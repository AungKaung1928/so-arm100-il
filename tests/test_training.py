"""train(): same seed -> same weights, statistics from the training episodes
only, final epoch returned, and a warm start continues the model it was given."""
import numpy as np
import pytest
import torch

from so_arm100_il.data import Episode, FrameDataset, compute_stats, split_episodes
from so_arm100_il.training import evaluate_l1, train


def _episodes(n=6, T=12, image=False):
    out = []
    for i in range(n):
        r = np.random.default_rng(i)
        out.append(Episode(state=(r.normal(size=(T, 15)) + i).astype(np.float32),
                           action=(r.normal(size=(T, 6)) * (i + 1)).astype(np.float32),
                           image=r.integers(0, 255, (T, 3, 16, 24), dtype=np.uint8) if image else None,
                           task="t", index=i))
    return out


def _train(eps, kind="state", seed=0, **kw):
    return train(eps, kind, epochs=2, batch_size=8, seed=seed, threads=1, log=lambda *_: None, **kw)


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


@pytest.mark.parametrize("kind", ["state", "act"])
def test_same_seed_same_weights_other_seed_other_weights(kind):
    eps = _episodes(image=kind != "state")
    kw = {"chunk": 4, "model_kwargs": {"keypoints": 4, "d_model": 32, "ff": 64}} if kind == "act" else {}
    m0, _, h0 = _train(eps, kind, seed=0, **kw)
    m1, _, h1 = _train(eps, kind, seed=0, **kw)
    m2, _, _ = _train(eps, kind, seed=1, **kw)
    assert _same(m0, m1) and [r["train_l1"] for r in h0] == [r["train_l1"] for r in h1]
    assert not _same(m0, m2)
    assert m0.chunk == kw.get("chunk", 1)


def test_stats_come_from_the_training_episodes_only():
    eps = _episodes()
    tr, va = split_episodes(len(eps), 0.2, seed=0)
    _, stats, hist = _train(eps, seed=0)
    want = compute_stats([eps[i] for i in tr])
    assert np.array_equal(stats.state_mean, want.state_mean)
    assert np.array_equal(stats.action_std, want.action_std)
    # the episodes are built to differ, so statistics over all of them are not the same
    assert len(va) == 1 and not np.allclose(stats.state_mean, compute_stats(eps).state_mean)
    assert len(hist) == 2 and np.isfinite(hist[-1]["val_l1"])


def test_model_is_returned_in_eval_mode_and_image_model_needs_images():
    model, _, _ = _train(_episodes())
    assert not model.training
    with pytest.raises(ValueError, match="needs images"):
        _train(_episodes(image=False), "image", model_kwargs={"keypoints": 4})


def test_warm_start_trains_the_model_it_was_given():
    eps = _episodes()
    m0, _, _ = _train(eps, seed=0)
    before = {k: v.clone() for k, v in m0.state_dict().items()}
    m1, _, _ = _train(eps, seed=1, init_model=m0)
    assert m1 is m0
    assert any(not torch.equal(before[k], v) for k, v in m1.state_dict().items())


def test_the_seed_changes_the_first_weights_and_the_split():
    eps = _episodes()
    start = [train(eps, "state", epochs=0, seed=s, threads=1, log=lambda *_: None)[0] for s in (0, 1)]
    assert not _same(*start)
    for seed in (0, 1):
        tr, _ = split_episodes(len(eps), 0.2, seed)
        assert np.array_equal(_train(eps, seed=seed)[1].state_mean, compute_stats([eps[i] for i in tr]).state_mean)
    assert not np.array_equal(split_episodes(len(eps), 0.2, 0)[0], split_episodes(len(eps), 0.2, 1)[0])


def test_validation_loss_is_measured_on_the_held_out_episodes():
    eps = _episodes()
    model, stats, hist = _train(eps, seed=0)
    _, va = split_episodes(len(eps), 0.2, seed=0)
    want = evaluate_l1(model, FrameDataset([eps[i] for i in va], stats, chunk=1, with_images=False), False)
    assert hist[-1]["val_l1"] == pytest.approx(want, rel=1e-6)


def test_learning_rate_falls_to_zero_over_the_epochs(monkeypatch):
    made = []

    class Spy(torch.optim.AdamW):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            made.append(self)

    monkeypatch.setattr(torch.optim, "AdamW", Spy)
    _train(_episodes())
    assert made[0].param_groups[0]["initial_lr"] == 1e-3
    assert made[0].param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)
