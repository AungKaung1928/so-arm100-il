"""Chunk 1 against chunk 20 in the same ACTLite: collect the runs into one table (docs/DETAILS.md).

Each cell was trained and evaluated with the repo's own commands, seeds S = 0 1 2, chunk C = 1 20:

    python train_bc.py --root data/lift_red --repo-id local/so_arm100_lift_red --model act \\
        --chunk C --seed S --threads 2 --out runs/bc_act_lift_cC_sS.pt
    python eval_policy.py --ckpt runs/bc_act_lift_cC_sS.pt --physics nominal --episodes 25 --seeds 4 \\
        --first-seed 1 --jobs 2 --out runs/eval_bc_act_lift_cC_sS.json

The logged val L1 of a chunk-20 model averages over 20 future steps, so it cannot be compared
with chunk 1. This script also computes the L1 of the action for the current step only, on the
same validation episodes, which can. Usage: python scripts/chunk_ablation.py
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from so_arm100_il.data import FrameDataset, load_dataset, split_episodes
from so_arm100_il.models import count_params
from so_arm100_il.policy import load_checkpoint


@torch.no_grad()
def first_step_l1(model, stats, val_episodes):
    ds = FrameDataset(val_episodes, stats, chunk=1)
    tot = 0.0
    for i in range(0, len(ds), 256):
        s, img, a, _ = ds[i:i + 256]
        tot += (model(s, img)[:, :1] - a).abs().mean(dim=(1, 2)).sum().item()
    return tot / len(ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/lift_red")
    ap.add_argument("--repo-id", default="local/so_arm100_lift_red")
    ap.add_argument("--chunks", type=int, nargs="+", default=[1, 20])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="runs/chunk_ablation.json")
    a = ap.parse_args()
    torch.set_num_threads(2)
    eps = load_dataset(a.root, a.repo_id)
    rows = []
    for c in a.chunks:
        for s in a.seeds:
            name = f"bc_act_lift_c{c}_s{s}"
            tr = json.load(open(f"runs/{name}.json"))
            ev = json.load(open(f"runs/eval_{name}.json"))
            model, stats, _ = load_checkpoint(f"runs/{name}.pt")
            assert (model.chunk, tr["chunk"], tr["seed"], tr["n_episodes_used"]) == (c, c, s, len(eps)), name
            r = ev["results"]["nominal"]
            _, val = split_episodes(len(eps), 0.2, s)
            rows.append({"chunk": c, "train_seed": s, "params": count_params(model), "epochs": tr["epochs"],
                         "demos": len(eps), "val_l1": tr["history"][-1]["val_l1"],
                         "val_l1_first_step": first_step_l1(model, stats, [eps[i] for i in val]),
                         "success": r["success_rate"], "per_eval_seed": r["per_seed"], "eval_seeds": r["seeds"],
                         "episodes_per_seed": r["n_episodes"], "train_wall_s": tr["wall_s"]})
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    with open(a.out, "w") as f:
        json.dump({"rows": rows}, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
