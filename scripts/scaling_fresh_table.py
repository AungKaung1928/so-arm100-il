"""The ACTLite scaling curve on fresh scenes next to the old one on demonstration scenes.

    python scripts/scaling_fresh_table.py

Prints the Markdown table for docs/DETAILS.md and the sentence for README.md, both built from
runs/scaling_act.json (evaluation seed 0, the demonstrations' own scenes),
runs/scaling_act_fresh_small.json (sizes 10 to 100, evaluation seed 1) and
runs/scaling_act_fresh.json (size 200, evaluation seed 1). tests/test_scaling_fresh.py checks
that the published text equals this output.
"""
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZES = (10, 25, 50, 100, 200)
HEAD = "| episodes | demonstration scenes (evaluation seed 0) | fresh scenes (evaluation seed 1) | change | fresh, training seeds 0 / 1 / 2 / 3 / 4 / 5 |"


def load(name, runs=os.path.join(ROOT, "runs")):
    """{size: {training seed: row}} of one scaling run file."""
    with open(os.path.join(runs, name)) as f:
        d = json.load(f)
    out = {}
    for r in d["rows"]:
        out.setdefault(r["size"], {})[r["seed"]] = r
    return out


def fresh_rows(runs=os.path.join(ROOT, "runs")):
    """Fresh-scene rows of all sizes: the small run plus the size-200 run."""
    return {**load("scaling_act_fresh_small.json", runs), **load("scaling_act_fresh.json", runs)}


def _ms(rows):
    v = [rows[s]["success"] for s in sorted(rows)]
    return statistics.mean(v), statistics.stdev(v)


def table(old, new, sizes=SIZES):
    """Markdown lines: one row per dataset size, mean ± sd over the training seeds."""
    lines = [HEAD, "|---|---|---|---|---|"]
    for n in sizes:
        (a, sa), (b, sb) = _ms(old[n]), _ms(new[n])
        seeds = " / ".join(f"{new[n][s]['success']:.2f}" for s in sorted(new[n]))
        lines.append(f"| {n} | {a:.2f} ± {sa:.2f} | {b:.2f} ± {sb:.2f} | {b - a:+.2f} | {seeds} |")
    return lines


def sentence(old, new, sizes=SIZES):
    """The README line: both sequences of means."""
    a = ", ".join(f"{_ms(old[n])[0]:.2f}" for n in sizes)
    b = ", ".join(f"{_ms(new[n])[0]:.2f}" for n in sizes)
    n = ", ".join(str(n) for n in sizes)
    return (f"- The 20-epoch scaling curve of `ACTLite` on fresh scenes, {len(new[sizes[0]])} training seeds per size: "
            f"mean {b} for {n} demonstrations, against {a} on the demonstrations' own scenes "
            f"([table](docs/DETAILS.md#the-whole-curve-on-fresh-scenes)).")


if __name__ == "__main__":
    old, new = load("scaling_act.json"), fresh_rows()
    print("\n".join(table(old, new)))
    print()
    print(sentence(old, new))
