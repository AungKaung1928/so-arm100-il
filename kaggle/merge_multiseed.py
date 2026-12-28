"""One table from the result files of multiseed.py. Metric and decision rule: kaggle/PLAN.md.

    python kaggle/merge_multiseed.py runs/multiseed/results --out runs/multiseed_table.json
"""
import argparse
import glob
import json
import math
import os

import numpy as np

FAIL_UNDER = 0.4
SHARED = ("settings", "data_sha256")


def load(folder):
    rows = []
    for p in sorted(glob.glob(os.path.join(folder, "c*_s*.json"))):
        with open(p) as f:
            rows.append(json.load(f))
    if not rows:
        raise SystemExit(f"no result files in {folder}")
    for r in rows:
        for k in SHARED:
            if r[k] != rows[0][k]:
                raise SystemExit(f"c{r['chunk']}_s{r['train_seed']} has another {k} than "
                                 f"c{rows[0]['chunk']}_s{rows[0]['train_seed']}: these runs cannot be compared")
    return rows


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, mid - half), min(1.0, mid + half)]


def decide(lo, hi):
    if lo > 0.10:
        down = math.floor(round(lo * 100, 6)) / 100      # "at least": never round up
        return f"chunking helps in this setup, by at least {down:.2f}"
    if lo > 0:
        return "chunking helps, the size is uncertain"
    if hi < 0:
        return "chunking hurts"
    return "no difference shown"


def merge(rows, planned, chunks=(1, 20), n_boot=10_000):
    by = {c: {r["train_seed"]: r["success"] for r in rows if r["chunk"] == c} for c in chunks}
    missing = [f"c{c}_s{s}" for s in planned for c in chunks if s not in by[c]]
    seeds = [s for s in planned if all(s in by[c] for c in chunks)]     # complete pairs only
    if not seeds:
        raise SystemExit("no training seed has a result in both arms yet")
    x = np.array([[by[c][s] for c in chunks] for s in seeds])           # (seeds, arms)
    boot = x[np.random.default_rng(0).integers(0, len(seeds), (n_boot, len(seeds)))].mean(axis=1)
    ci = lambda v: [float(q) for q in np.percentile(v, [2.5, 97.5])]
    arms = []
    for i, c in enumerate(chunks):
        k = int((x[:, i] < FAIL_UNDER).sum())
        arms.append({"chunk": c, "n_train_seeds": len(seeds), "mean": float(x[:, i].mean()), "ci95": ci(boot[:, i]),
                     "sd": float(x[:, i].std(ddof=1)) if len(seeds) > 1 else None, "min": float(x[:, i].min()),
                     "max": float(x[:, i].max()), "runs_under_0.4": k, "share_under_0.4": k / len(seeds),
                     "share_ci95": wilson(k, len(seeds)), "per_seed": x[:, i].tolist()})
    diff = {"mean": float((x[:, 1] - x[:, 0]).mean()), "ci95": ci(boot[:, 1] - boot[:, 0])}
    return {"seeds": seeds, "missing": missing, "arms": arms, "difference": diff,
            "decision": None if missing else decide(*diff["ci95"]),
            "settings": rows[0]["settings"], "data_sha256": rows[0]["data_sha256"]}


def table(m):
    span = lambda v: f"{v[0]:.2f} to {v[1]:.2f}"
    out = ["| chunk | training seeds | mean success | 95 % interval | lowest / highest run | runs under 0.4 | 95 % interval |",
           "|---|---|---|---|---|---|---|"]
    for a in m["arms"]:
        out.append(f"| {a['chunk']} | {a['n_train_seeds']} | {a['mean']:.2f} | {span(a['ci95'])} | {a['min']:.2f} / {a['max']:.2f} "
                   f"| {a['runs_under_0.4']} of {a['n_train_seeds']} | {span(a['share_ci95'])} |")
    lo, hi = m["difference"]["ci95"]
    out += ["", f"Difference: {m['difference']['mean']:+.2f} (95 % interval {lo:.3f} to {hi:.3f})"]
    out.append(f"Decision: {m['decision']}" if m["decision"] else
               f"INCOMPLETE, no decision: {len(m['missing'])} runs missing ({' '.join(m['missing'])})")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--train-seeds", type=int, nargs="+", default=list(range(16)), help="the planned seeds")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = merge(load(a.folder), a.train_seeds)
    print(table(m))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(m, f, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
