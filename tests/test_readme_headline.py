"""README.md headline table and first sentence match the saved JSONs (DETAILS.md has its own tests)."""
import ast
import json
import os

from _fresh import fresh, ms as _ms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = open(os.path.join(ROOT, "README.md")).read()
FLAT = " ".join(README.split())


def _load(name):
    return json.load(open(os.path.join(ROOT, "runs", name)))


def _act_chunk():
    """ACTLite's default chunk length, read from models.py by ast (no torch import)."""
    tree = ast.parse(open(os.path.join(ROOT, "so_arm100_il", "models.py")).read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ACTLite")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    a = init.args
    return dict(zip([x.arg for x in a.args[-len(a.defaults):]], [d.value for d in a.defaults]))["chunk"]


def test_readme_how_it_works_chunk():
    assert f"`ACTLite` (chunk of {_act_chunk()} actions)" in README


def test_headline_table():
    expert = _load("expert_lift_bench.json")["cells"]["nominal"]
    image = _load("eval_bc_image_lift.json")["results"]["nominal"]
    dagger = _load("dagger_image_lift.json")["final"]
    act = _load("eval_bc_act_lift.json")["results"]["nominal"]
    for row in (
        f"| scripted expert (bench ceiling) | true cube pose | IK waypoints | {_ms(expert)} |",
        f"| BC, `ImagePolicy` | image + proprio | 1 action | {_ms(image)} |",
        f"| DAgger, `ImagePolicy` | image + proprio, + 100 relabelled rollouts | 1 action | {_ms(dagger)} |",
        f"| BC, `ACTLite` | image + proprio | chunk of {_act_chunk()} actions | {_ms(act)} |",
    ):
        assert row in README, row


def test_first_sentence():
    act = fresh(_load("eval_bc_act_lift.json")["results"]["nominal"])["success_rate"]
    image = fresh(_load("eval_bc_image_lift.json")["results"]["nominal"])["success_rate"]
    dagger = fresh(_load("dagger_image_lift.json")["final"])["success_rate"]
    assert (f"lifts the cube {act:.2f} of the time (one training seed) where single-step behaviour "
            f"cloning reaches {image:.2f} and DAgger {dagger:.2f}") in FLAT


def test_training_variability_reads_the_retrained_runs():
    published = _load("bc_act_lift.json")
    mean, rates = {}, {}
    for chunk in (1, 20):
        evals = []
        for s in (0, 1, 2):
            run = _load(f"bc_act_lift_c{chunk}_s{s}.json")
            differs = {k for k in published if published[k] != run[k]} - {"out", "history", "wall_s", "seed", "chunk"}
            assert differs == {"threads"} and (run["seed"], run["chunk"]) == (s, chunk), differs
            evals.append(_load(f"eval_bc_act_lift_c{chunk}_s{s}.json")["results"]["nominal"])
            assert evals[-1]["seeds"] == [1, 2, 3, 4] and evals[-1]["n_episodes"] == 25
        rates[chunk] = [e["success_rate"] for e in evals]
        mean[chunk] = sum(rates[chunk]) / 3
    a, b, c = (f"{r:.2f}" for r in rates[20])
    assert (f"({run['n_episodes_used']} demonstrations, {run['epochs']} epochs, chunk 20): {a}, {b} and {c} for training "
            f"seeds 0, 1 and 2, mean {mean[20]:.2f}, each on 25 episodes × 4 evaluation seeds. The one difference is "
            f"{run['threads']} CPU threads instead of {published['threads']}") in FLAT
    a, b, c = (f"{r:.2f}" for r in rates[1])
    assert f"chunk 1: {a}, {b} and {c}, mean {mean[1]:.2f}. Chunking helps" in FLAT
    # "the training seed changes the result more than the evaluation seeds do" (evals: chunk 20)
    assert max(rates[20]) - min(rates[20]) > max(max(e["per_seed"]) - min(e["per_seed"]) for e in evals)
    # "one of the better runs"
    assert fresh(_load("eval_bc_act_lift.json")["results"]["nominal"])["success_rate"] > mean[20] + 0.1


def test_correction_line():
    overlap = _load("scene_overlap.json")["matched_demo"]
    n = {s: sum(k is not None for k in v) for s, v in overlap.items()}
    assert f"({n['0']} of its {len(overlap['0'])} episodes matched one)" in FLAT
    assert [n[s] for s in "1234"] == [0, 0, 0, 0]
    old = [_load("eval_bc_image_lift.json")["results"]["nominal"], _load("dagger_image_lift.json")["final"],
           _load("eval_bc_act_lift.json")["results"]["nominal"]]
    a, b, c = (f"{r['success_rate']:.2f}" for r in old)
    assert f"With all 5 seeds the three learned rows read {a}, {b} and {c}." in FLAT
