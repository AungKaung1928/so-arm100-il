"""The table "Why are 6 runs weak?" in docs/DETAILS.md is rebuilt from the run files."""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(path):
    with open(path) as f:
        return json.load(f)


def row(runs, loss):
    good = [r[loss] for r in runs if r["success"] >= 0.4]
    weak = [r[loss] for r in runs if r["success"] < 0.4]
    right = sum(w > g for w in weak for g in good)
    return (f"| {min(good):.3f} to {max(good):.3f} | {min(weak):.3f} to {max(weak):.3f} "
            f"| {right} of {len(good) * len(weak)} |")


def test_loss_table_is_rebuilt_from_the_run_files():
    first = [read(p) for p in glob.glob(os.path.join(ROOT, "runs/multiseed/results/c20_*.json"))]
    second = read(os.path.join(ROOT, "runs/multiseed/second_set.json"))["rows"]
    assert len(first) == len(second) == 16
    with open(os.path.join(ROOT, "docs/DETAILS.md")) as f:
        section = f.read().split("### Why are 6 runs weak?")[1].split("\nFiles:")[0]
    lines = [x for x in section.splitlines() if "training L1 |" in x or "validation L1 |" in x]
    want = [row(runs, loss) for runs in (first, second) for loss in ("train_l1", "val_l1")]
    assert len(lines) == 4
    for line, end in zip(lines, want):
        assert line.endswith(end), (line, end)
