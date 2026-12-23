"""Train and evaluate ACTLite with chunk 1 and chunk 20 over many training seeds; resumable.

    python kaggle/multiseed.py --out runs/multiseed --device cuda --jobs 4 --budget-h 10

Design and decision rule: kaggle/PLAN.md. Everything lives under --out:
    data/                 the demonstrations, recorded once
    settings.json         what every run of this folder shares; a rerun with other settings is refused
    ckpt/c20_s3.pt|.json  one trained policy and its training log
    parts/c20_s3_e1.json  the episodes of one evaluation seed
    results/c20_s3.json   one finished run, the input of merge_multiseed.py

Each file is written whole or not at all, and finished files are skipped. After --budget-h hours no
new training or evaluation unit starts, and the exit status is 75: run the same command again.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import mujoco
import numpy as np
import torch

import eval_policy as E
from so_arm100_il.data import load_dataset
from so_arm100_il.policy import load_checkpoint, save_checkpoint
from so_arm100_il.training import train

TASK, REPO_ID = "lift:red", "local/so_arm100_lift_red"
ENSEMBLE_M, IMAGE_H, IMAGE_W = 0.1, 96, 128


def write_json(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(path + ".tmp", path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def git_commit():
    git = lambda *a: subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, check=True).stdout.strip()
    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def gl_renderer():
    """The name of what draws the camera image: a GPU, or llvmpipe (software)."""
    from OpenGL import GL
    from so_arm100_sim import render, scene
    r = render.Renderer(scene.build_model(1), 16, 16)
    name = GL.glGetString(GL.GL_RENDERER).decode()
    r.close()
    return name


def make_settings(a):
    return {"task": TASK, "physics": "nominal", "demos": a.demos, "epochs": a.epochs, "batch_size": 64, "lr": 1e-3,
            "eval_seeds": a.eval_seeds, "episodes_per_seed": a.episodes, "ensemble_m": ENSEMBLE_M,
            "image": [IMAGE_H, IMAGE_W], "git_commit": git_commit(),
            "device": torch.cuda.get_device_name(0) if a.device == "cuda" else "cpu",
            "gl_renderer": gl_renderer(), "torch": torch.__version__, "mujoco": mujoco.__version__,
            "python": "%d.%d" % sys.version_info[:2]}


def check_settings(out, settings):
    path = os.path.join(out, "settings.json")
    if not os.path.exists(path):
        write_json(path, settings)
        return
    old = read_json(path)
    diff = {k: (old.get(k), settings.get(k)) for k in {*old, *settings} if old.get(k) != settings.get(k)}
    if diff:
        raise SystemExit(f"{path} was made with other settings (saved, now): {diff}\n"
                         "Continue with the same settings, or use a new --out.")


def record(out, demos):
    """Record into data.tmp and rename, so a killed recording is never taken for a finished one."""
    data, tmp = os.path.join(out, "data"), os.path.join(out, "data.tmp")
    if os.path.exists(data):
        return data
    shutil.rmtree(tmp, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "so_arm100_sim.record", "--root", tmp, "--repo-id", REPO_ID, "--tasks", TASK,
                    "--episodes", str(demos), "--height", str(IMAGE_H), "--width", str(IMAGE_W)], check=True)
    os.replace(tmp, data)
    return data


def data_sha256(eps):
    h = hashlib.sha256()
    for e in eps:
        for x in (e.state, e.action, e.image):
            h.update(x.tobytes())
    return h.hexdigest()


def train_one(eps, chunk, seed, a, ckpt):
    t0 = time.perf_counter()
    model, stats, hist = train(eps, "act", epochs=a.epochs, batch_size=64, lr=1e-3, seed=seed, chunk=chunk,
                               threads=a.threads, device=a.device)
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    save_checkpoint(ckpt + ".tmp", model, stats, {"chunk": chunk, "seed": seed})
    os.replace(ckpt + ".tmp", ckpt)
    write_json(ckpt[:-3] + ".json", {"chunk": chunk, "train_seed": seed, "ckpt_sha256": sha256_file(ckpt),
                                     "data_sha256": data_sha256(eps), "n_demos": len(eps),
                                     "wall_s": time.perf_counter() - t0, "history": hist})


def trained(ckpt):
    """The training log if this checkpoint is finished, else None."""
    log = ckpt[:-3] + ".json"
    if os.path.exists(log) and os.path.exists(ckpt):
        d = read_json(log)
        if d["ckpt_sha256"] == sha256_file(ckpt):
            return d
    return None


def finished_part(path, sha, episodes):
    if os.path.exists(path):
        p = read_json(path)
        if p["ckpt_sha256"] == sha and len(p["episodes"]) == episodes:
            return p
    return None


def run_units(todo, jobs, in_budget, keep):
    """todo: (key, run_unit arguments). Calls keep(key, unit) as each one ends."""
    if jobs == 1:
        for key, x in todo:
            if not in_budget():
                return
            keep(key, E.run_unit(*x))
        return
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn"), initializer=E._one_thread) as pool:
        queue, running = list(todo), {}
        while queue or running:
            while queue and len(running) < jobs and in_budget():
                key, x = queue.pop(0)
                running[pool.submit(E.run_unit, *x)] = key
            if not running:
                return
            for f in wait(running, return_when=FIRST_COMPLETED).done:
                keep(running.pop(f), f.result())


def run(a, log=print):
    """Returns True when every requested run has a result file."""
    t0 = time.perf_counter()
    in_budget = lambda: a.budget_h is None or time.perf_counter() - t0 < a.budget_h * 3600
    path = lambda *p: os.path.join(a.out, *p)
    settings = make_settings(a)
    check_settings(a.out, settings)
    log(json.dumps(settings))
    # seed by seed, both arms: a stopped session has complete pairs
    runs = [(c, s) for s in a.train_seeds for c in a.chunks]
    ckpt = {(c, s): path("ckpt", f"c{c}_s{s}.pt") for c, s in runs}

    todo = [r for r in runs if trained(ckpt[r]) is None]
    log(f"training: {len(runs) - len(todo)} done, {len(todo)} to run")
    if todo and in_budget():
        eps = load_dataset(record(a.out, a.demos), REPO_ID)
        for c, s in todo:
            if not in_budget():
                break
            train_one(eps, c, s, a, ckpt[c, s])
            log(f"trained c{c}_s{s}  [{(time.perf_counter() - t0) / 60:.1f} min]")
    logs = {r: trained(ckpt[r]) for r in runs}

    def part_path(c, s, e):
        return path("parts", f"c{c}_s{s}_e{e}.json")

    def finish(c, s):
        """Write the result of a run once all its evaluation seeds exist."""
        parts = [finished_part(part_path(c, s, e), logs[c, s]["ckpt_sha256"], a.episodes) for e in a.eval_seeds]
        if None in parts:
            return False
        per_seed = [float(np.mean([x["success"] for x in p["episodes"]])) for p in parts]
        write_json(path("results", f"c{c}_s{s}.json"), {
            "chunk": c, "train_seed": s, "success": float(np.mean(per_seed)), "per_eval_seed": per_seed,
            "train_l1": logs[c, s]["history"][-1]["train_l1"], "val_l1": logs[c, s]["history"][-1]["val_l1"],
            "train_wall_s": logs[c, s]["wall_s"], "eval_wall_s": sum(p["wall_s"] for p in parts),
            "ckpt_sha256": logs[c, s]["ckpt_sha256"], "data_sha256": logs[c, s]["data_sha256"], "settings": settings})
        return True

    units = []
    for c, s in runs:
        if logs[c, s] is None or finish(c, s):
            continue
        kw = E.env_kwargs_for(load_checkpoint(ckpt[c, s])[0], IMAGE_H, IMAGE_W)
        units += [((c, s, e), (ckpt[c, s], ENSEMBLE_M, TASK, "nominal", e, a.episodes, kw)) for e in a.eval_seeds
                  if finished_part(part_path(c, s, e), logs[c, s]["ckpt_sha256"], a.episodes) is None]
    log(f"evaluation: {len(units)} units to run, {a.jobs} processes")
    t1, n = time.perf_counter(), 0

    def keep(key, unit):
        nonlocal n
        c, s, e = key
        write_json(part_path(c, s, e), {**unit, "ckpt_sha256": logs[c, s]["ckpt_sha256"]})
        finish(c, s)
        n += 1
        left = (time.perf_counter() - t1) / n * (len(units) - n) / 60
        log(f"c{c}_s{s} eval seed {e}: success {np.mean([x['success'] for x in unit['episodes']]):.2f}, "
            f"{unit['wall_s']:.0f} s  [{n}/{len(units)}, about {left:.0f} min left]")

    run_units(units, a.jobs, in_budget, keep)
    missing = [f"c{c}_s{s}" for c, s in runs if logs[c, s] is None or not finish(c, s)]
    log(f"{len(runs) - len(missing)} of {len(runs)} runs finished" + (f"; missing: {' '.join(missing)}" if missing else ""))
    return not missing


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/multiseed")
    ap.add_argument("--chunks", type=int, nargs="+", default=[1, 20])
    ap.add_argument("--train-seeds", type=int, nargs="+", default=list(range(16)))
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=[1, 2, 3, 4], help="0 would repeat the demonstrations' scenes")
    ap.add_argument("--episodes", type=int, default=25, help="per evaluation seed")
    ap.add_argument("--demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads of the training process")
    ap.add_argument("--jobs", type=int, default=1, help="evaluation processes, one thread each")
    ap.add_argument("--budget-h", type=float, default=None)
    a = ap.parse_args(argv)
    if 0 in a.eval_seeds:
        ap.error("evaluation seed 0 repeats the scenes of the demonstrations")
    return a


if __name__ == "__main__":
    sys.exit(0 if run(parse()) else E.INCOMPLETE)
