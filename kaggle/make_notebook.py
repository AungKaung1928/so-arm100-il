"""Writes multiseed.ipynb (Kaggle; GPU T4 x2 or CPU only; Internet on). Steps: kaggle/RUNBOOK.md

    python kaggle/make_notebook.py --rev <commit that is on GitHub>
    python kaggle/make_notebook.py --rev <commit> --train-seeds 0 1 2 3 4 5 6 7 --out part_a.ipynb   # one of several notebooks

The notebook clones the repository at that commit, so the code it runs is the code reviewed here.
Kept as a script so the notebook is diffable and testable (tests/test_multiseed.py).
"""
import argparse
import json
import os

URL = "https://github.com/AungKaung1928/so-arm100-il"
# multiseed.data_sha256 of the laptop's 200 demonstrations: every state, action and decoded image
DATA_SHA256 = "2f9620d43cbbe5ac351ece3abb48d5b244ad277704db976bdc82d895d639bd07"

MD = """# ACTLite, chunk 1 against chunk 20, 16 training seeds each

Question, decision rule and cost: `kaggle/PLAN.md`. Clicks and problems: `kaggle/RUNBOOK.md`.
Start it with **Save Version -> Save & Run All (Commit)**. It stops starting new work after `BUDGET_HOURS`.
If it did not finish, add the output of this version as an input of the notebook and run it again: it continues.
Result: `/kaggle/working/multiseed/results/*.json` and `multiseed_table.json`."""

CELLS = [
    """TRAIN_SEEDS = SEEDS_HERE
import time
T_START = time.time()
BUDGET_HOURS = 10.0     # no new unit after this; Kaggle stops a session at 12 h
import glob, os, shutil, subprocess
OUT = "/kaggle/working/multiseed"
REPO, PY = "/kaggle/temp/so-arm100-il", "/kaggle/temp/venv/bin/python"
os.makedirs("/kaggle/temp", exist_ok=True)
DEVICE = "cuda" if shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi"]).returncode == 0 else "cpu"
print("device", DEVICE, "| CPU cores", os.cpu_count(), "|", next(l for l in open("/proc/cpuinfo") if l.startswith("model name")).strip())""",
    """%%bash
set -e
git clone -q URL_HERE /kaggle/temp/so-arm100-il
cd /kaggle/temp/so-arm100-il
git checkout -q REV_HERE
pip -q install uv
uv venv -q -p 3.12 /kaggle/temp/venv
# cu126: runs on older NVIDIA drivers than the default build; it also works without a GPU
uv pip -q install -p /kaggle/temp/venv/bin/python torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
grep -v -e mediapipe -e opencv -e matplotlib requirements.txt > /kaggle/temp/req.txt
# the laptop's versions, so that notebooks started at different times are equal
printf '%s\\n' numpy==2.2.6 pyarrow==25.0.1 pillow==12.3.0 PyOpenGL==3.1.10 pandas==2.3.3 >> /kaggle/temp/req.txt
uv pip -q install -p /kaggle/temp/venv/bin/python -r /kaggle/temp/req.txt""",
    """if DEVICE == "cuda":   # a real operation: is_available() is also true on a GPU the build does not support
    subprocess.run([PY, "-c", "import torch; x = torch.ones(8, 8, device='cuda'); print(torch.__version__, (x @ x).sum().item())"], check=True)
def gl(backend):
    r = subprocess.run([PY, "kaggle/gl_check.py"], capture_output=True, text=True, cwd=REPO,
                       env=dict(os.environ, MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend))
    if r.returncode:
        print(backend, "failed:", r.stderr[-600:])
        return None
    return r.stdout.strip()
BACKEND = "egl"
if gl(BACKEND) is None:
    subprocess.run("apt-get -qq update && apt-get -qq install -y libegl1 libgl1 libosmesa6 > /dev/null", shell=True, check=True)
    BACKEND = "egl" if gl("egl") else "osmesa"
print("GL:", BACKEND, "|", gl(BACKEND))   # NVIDIA = fast; llvmpipe = software, slow
assert gl(BACKEND), "no GL backend"
os.environ.update(MUJOCO_GL=BACKEND, PYOPENGL_PLATFORM=BACKEND)""",
    """saved = glob.glob("/kaggle/input/**/multiseed/settings.json", recursive=True)
assert len(saved) <= 1, f"attach only the newest output: {saved}"
if saved:
    shutil.copytree(os.path.dirname(saved[0]), OUT, dirs_exist_ok=True)
    print("continuing from", saved[0], "|", len(glob.glob(OUT + "/results/*.json")), "runs finished")
if not os.path.exists(OUT + "/data"):    # multiseed.py records only when this folder is missing
    src = [p for p in glob.glob("/kaggle/input/**/recording_log.json", recursive=True) if "/multiseed/" not in p]
    assert len(src) == 1, f"attach the private dataset with the laptop's demonstrations: {src}"
    shutil.copytree(os.path.dirname(src[0]), OUT + "/data")
code = ("import sys; sys.path.insert(0, 'kaggle'); import multiseed as R; "
        "print(R.data_sha256(R.load_dataset(sys.argv[1], R.REPO_ID)))")
r = subprocess.run([PY, "-c", code, OUT + "/data"], cwd=REPO, capture_output=True, text=True)
print("demonstrations", r.stdout.strip(), r.stderr[-1500:] if r.returncode else "")
assert r.stdout.split()[-1:] == ["SHA_HERE"], "not the laptop's demonstrations: nothing is trained\"""",
    """hours = BUDGET_HOURS - (time.time() - T_START) / 3600
rc = subprocess.run([PY, "-u", "kaggle/multiseed.py", "--out", OUT, "--device", DEVICE, "--threads", str(os.cpu_count()),
                     "--jobs", str(os.cpu_count()), "--budget-h", f"{hours:.2f}", "--train-seeds", *map(str, TRAIN_SEEDS)], cwd=REPO).returncode
print({0: "all runs finished", 75: "time budget spent: attach this output and run again"}.get(rc, f"failed, exit {rc}"))
if glob.glob(OUT + "/results/*.json"):   # not an error while no seed has both arms
    subprocess.run([PY, "kaggle/merge_multiseed.py", OUT + "/results", "--out", OUT + "/multiseed_table.json"], cwd=REPO)
assert rc in (0, 75), "read the message above; finished files are kept in the output\"""",
]


def build(rev, seeds=range(16)):
    code = [c.replace("URL_HERE", URL).replace("REV_HERE", rev).replace("SHA_HERE", DATA_SHA256)
            .replace("SEEDS_HERE", str(list(seeds))) for c in CELLS]
    cells = [{"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(True)}]
    cells += [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c.splitlines(True)}
              for c in code]
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", required=True)
    ap.add_argument("--train-seeds", type=int, nargs="+", default=list(range(16)))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "multiseed.ipynb"))
    a = ap.parse_args()
    with open(a.out, "w") as f:
        json.dump(build(a.rev, a.train_seeds), f, indent=1)
    print(a.out)
