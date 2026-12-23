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


def test_training_variability_reads_the_two_retrained_runs():
    published = _load("bc_act_lift.json")
    runs, evals = zip(*((_load(f"bc_act_lift_c20_s{s}.json"),
                         _load(f"eval_bc_act_lift_c20_s{s}.json")["results"]["nominal"]) for s in (0, 1)))
    for s, (run, ev) in enumerate(zip(runs, evals)):
        differs = {k for k in published if published[k] != run[k]} - {"out", "history", "wall_s"}
        assert differs - {"seed"} == {"threads"} and run["seed"] == s, differs
        assert ev["seeds"] == [1, 2, 3, 4]
    rate = [r["success_rate"] for r in evals]
    r = runs[0]
    assert (f"({r['n_episodes_used']} demonstrations, {r['epochs']} epochs, chunk {r['chunk']}): "
            f"{rate[0]:.2f} for training seed 0 and {rate[1]:.2f} for training seed 1, each on "
            f"{evals[0]['n_episodes']} episodes × {len(evals[0]['seeds'])} evaluation seeds. The one difference is "
            f"{r['threads']} CPU threads instead of {published['threads']}") in FLAT
    # "the training seed changes the result more than the evaluation seeds do"
    assert abs(rate[0] - rate[1]) > max(max(e["per_seed"]) - min(e["per_seed"]) for e in evals)


def test_correction_line():
    overlap = _load("scene_overlap.json")["matched_demo"]
    n = {s: sum(k is not None for k in v) for s, v in overlap.items()}
    assert f"({n['0']} of its {len(overlap['0'])} episodes matched one)" in FLAT
    assert [n[s] for s in "1234"] == [0, 0, 0, 0]
    old = [_load("eval_bc_image_lift.json")["results"]["nominal"], _load("dagger_image_lift.json")["final"],
           _load("eval_bc_act_lift.json")["results"]["nominal"]]
    a, b, c = (f"{r['success_rate']:.2f}" for r in old)
    assert f"With all 5 seeds the three learned rows read {a}, {b} and {c}." in FLAT
