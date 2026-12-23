"""Tiny end-to-end run of the experiment on the CPU, under 5 minutes: 2 seeds, 4 demonstrations, 1 epoch,
2 episodes per run. No GPU and nothing Kaggle-specific is tested.

    python kaggle/preflight.py

Runs the real scripts as separate processes: a first call with no time left (must stop with status 75),
a second that finishes, a third that must find nothing to do, then the merge.
"""
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def call(script, *args):
    t0 = time.time()
    rc = subprocess.run([sys.executable, os.path.join(HERE, script), *args]).returncode
    print(f"== {script}: exit {rc}, {time.time() - t0:.0f} s", flush=True)
    return rc


with tempfile.TemporaryDirectory() as tmp:
    out = os.path.join(tmp, "multiseed")
    tiny = ["--out", out, "--train-seeds", "0", "1", "--demos", "4", "--epochs", "1", "--eval-seeds", "1", "2",
            "--episodes", "1", "--jobs", "2"]
    assert call("multiseed.py", *tiny, "--budget-h", "0") == 75
    assert call("multiseed.py", *tiny) == 0
    stamps = {f: os.stat(os.path.join(out, "ckpt", f)).st_mtime_ns for f in os.listdir(os.path.join(out, "ckpt"))}
    assert call("multiseed.py", *tiny) == 0
    assert stamps == {f: os.stat(os.path.join(out, "ckpt", f)).st_mtime_ns for f in stamps}, "a finished run was trained again"
    assert len(os.listdir(os.path.join(out, "results"))) == 4
    assert call("merge_multiseed.py", os.path.join(out, "results"), "--train-seeds", "0", "1") == 0
print("preflight ok")
