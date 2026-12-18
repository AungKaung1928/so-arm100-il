"""Closed-loop compounding error of a policy against the scripted expert (docs/DETAILS.md).

For each evaluation seed, run the expert and the policy from the same reset (same env seed,
same episode seed as eval_policy.py, episode 0) and log the worst-joint |q_policy - q_expert|
(rad) at every step, time-aligned. Writes runs/compounding_error.json.
Usage: python scripts/compounding_error.py [--ckpt runs/bc_image_lift.pt --seeds 0 1 2]
Single core (one GL thread, one torch thread).
"""
import argparse, json, os, sys
os.environ.setdefault("LP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from so_arm100_sim.env import ArmEnv, TaskSpec
from so_arm100_sim.expert import ScriptedExpert
from so_arm100_il.policy import policy_factory_from_checkpoint
from eval_policy import env_kwargs_for


def trajectory(env, act, ep_seed):
    obs = env.reset(seed=ep_seed)
    q, done = [], False
    while not done:
        obs, _, done, _ = env.step(act(obs))
        q.append(env.arm_qpos().copy())
    return np.array(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/bc_image_lift.pt")
    ap.add_argument("--task", default="lift:red")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--image-h", type=int, default=96)
    ap.add_argument("--image-w", type=int, default=128)
    ap.add_argument("--out", default="runs/compounding_error.json")
    a = ap.parse_args()
    torch.set_num_threads(1)
    factory, model = policy_factory_from_checkpoint(a.ckpt)
    kw = env_kwargs_for(model, a.image_h, a.image_w)
    kw["terminate_on_success"] = False   # both run to the step limit, so steps align
    out = {"args": vars(a), "unit": "rad, max over joints of |q_policy - q_expert|", "seeds": {}}
    for s in a.seeds:
        ep_seed = s * 10_007   # eval_policy.run_unit, episode 0
        env = ArmEnv(TaskSpec.parse(a.task), seed=s, **kw)
        env.reset(seed=ep_seed)
        expert = ScriptedExpert(env, seed=ep_seed)
        qe = trajectory(env, lambda o: expert.act(o), ep_seed)
        policy = factory(env)
        if hasattr(policy, "reset"):
            policy.reset()
        qp = trajectory(env, policy.act, ep_seed)
        env.close()
        n = min(len(qe), len(qp))
        err = np.abs(qp[:n] - qe[:n]).max(1)
        out["seeds"][str(s)] = {"err": err.round(5).tolist(), "steps_expert": len(qe),
                                "steps_policy": len(qp)}
        print(f"seed {s}: mean err steps 0-9 {err[:10].mean():.3f}, "
              f"max steps 60-150 {err[60:150].max() if n > 60 else float('nan'):.3f} rad, "
              f"steps expert {len(qe)} policy {len(qp)}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
