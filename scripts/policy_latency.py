"""Per-step inference latency and parameter counts of the three policies, CPU, batch 1.

Times `LearnedPolicy.act(obs)`: state normalisation, forward pass, temporal ensembling
for the chunked model, action de-normalisation. That is what one 20 Hz control step pays
on top of the simulator. Rendering is not included. The three policies are interleaved
call by call so a busy moment on the machine hits all of them.

    python scripts/policy_latency.py --threads 2 --n 2000 --out runs/policy_latency.json

`image` and `act` are the trained checkpoints in runs/. No StateMLP checkpoint is kept,
so `state` is a freshly initialised model with identity statistics: same cost, random
weights. Latency does not depend on the weights.
"""
import argparse, json, os, platform, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
from so_arm100_il.data import ACT_DIM, STATE_DIM, Stats
from so_arm100_il.models import build, count_params
from so_arm100_il.policy import LearnedPolicy, load_checkpoint


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            return next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-ckpt", default="runs/bc_image_lift.pt")
    ap.add_argument("--act-ckpt", default="runs/bc_act_lift.pt")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--image-h", type=int, default=96)
    ap.add_argument("--image-w", type=int, default=128)
    ap.add_argument("--out", default="runs/policy_latency.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t_start = time.perf_counter()

    torch.manual_seed(0)
    ident = Stats(np.zeros(STATE_DIM, np.float32), np.ones(STATE_DIM, np.float32),
                  np.zeros(ACT_DIM, np.float32), np.ones(ACT_DIM, np.float32))
    policies = {"state": (LearnedPolicy(build("state"), ident), "fresh init")}
    for kind, path in (("image", a.image_ckpt), ("act", a.act_ckpt)):
        model, stats, _ = load_checkpoint(path)
        assert model.kind == kind, (path, model.kind)
        policies[kind] = (LearnedPolicy(model, stats), path)

    rng = np.random.default_rng(0)
    obs = [{"state": rng.standard_normal(STATE_DIM).astype(np.float32),
            "image": rng.integers(0, 255, (a.image_h, a.image_w, 3), dtype=np.uint8)}
           for _ in range(100)]
    ts = {k: [] for k in policies}
    for k, (p, _) in policies.items():
        p.reset()
        for o in obs[:50]:                 # warm-up, also fills the ensembler buffer
            p.act(o)
    order = list(policies)
    for i in range(a.n):
        o = obs[i % len(obs)]
        for k in (order if i % 2 == 0 else order[::-1]):
            t0 = time.perf_counter()
            policies[k][0].act(o)
            ts[k].append(time.perf_counter() - t0)

    out = {"command": "python " + " ".join(sys.argv), "n": a.n, "batch": 1, "threads": a.threads,
           "image_hw": [a.image_h, a.image_w], "torch": torch.__version__,
           "cpu": cpu_name(), "timed": "LearnedPolicy.act(obs)",
           "policies": {}}
    for k, (p, src) in policies.items():
        ms = np.asarray(ts[k]) * 1e3
        out["policies"][k] = {"weights": src, "params": count_params(p.model), "chunk": p.model.chunk,
                              "mean_ms": float(ms.mean()), "p50_ms": float(np.median(ms)),
                              "p99_ms": float(np.percentile(ms, 99)), "max_ms": float(ms.max())}
        r = out["policies"][k]
        print(f"{k:6s} {r['params']:>8,} params  chunk {r['chunk']:2d}  mean {r['mean_ms']:.3f}  "
              f"p50 {r['p50_ms']:.3f}  p99 {r['p99_ms']:.3f} ms  (n {a.n}, {a.threads} threads)")
    out["wall_s"] = time.perf_counter() - t_start
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
