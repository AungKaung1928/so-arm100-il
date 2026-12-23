"""How many evaluation episodes start from a scene the demonstrations were recorded on.

Resets the env as eval_policy.py does (episode j of evaluation seed s: `s * 10_007 + j`) and looks
for a demonstration whose first observation is the same: joint state within 1e-5 and every image
pixel equal. Needs the recorded dataset. Writes runs/scene_overlap.json.

    python scripts/eval_scene_overlap.py --root data/lift_red --repo-id local/so_arm100_lift_red
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from so_arm100_sim.env import ArmEnv
from so_arm100_il.data import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--task", default="lift:red")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    ap.add_argument("--out", default="runs/scene_overlap.json")
    a = ap.parse_args()
    demos = load_dataset(a.root, a.repo_id)
    first = np.stack([d.state[0] for d in demos])
    h, w = demos[0].image.shape[2:]
    out = {"args": vars(a), "demos": len(demos), "matched_demo": {}}
    for s in a.seeds:
        env = ArmEnv(a.task, obs_mode="proprio", action_mode="absolute", seed=s,
                     image={"camera": "front", "height": h, "width": w})
        found = []                       # index of the matching demonstration, or None
        for j in range(a.episodes):
            obs = env.reset(seed=s * 10_007 + j)
            d = np.abs(first - obs["state"]).max(1)
            k = int(d.argmin())
            same = d[k] < 1e-5 and np.array_equal(demos[k].image[0], obs["image"].transpose(2, 0, 1))
            found.append(k if same else None)
        env.close()
        out["matched_demo"][str(s)] = found
        print(f"evaluation seed {s}: {sum(k is not None for k in found)} of {a.episodes} episodes start from a demonstration's scene")
    # scaling.py's original protocol: the first 50 episodes of seed 0, models trained on the first n demonstrations
    if 0 in a.seeds:
        out["scaling_overlap"] = {str(n): sum(k is not None and k < n for k in out["matched_demo"]["0"][:50])
                                  for n in a.sizes}
        print("of the first 50 episodes of seed 0, among the first n demonstrations:", out["scaling_overlap"])
    with open(a.out, "w") as f:
        json.dump(out, f)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
