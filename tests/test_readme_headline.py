"""README.md headline table and first sentence match the saved JSONs (DETAILS.md has its own tests)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = open(os.path.join(ROOT, "README.md")).read()
FLAT = " ".join(README.split())


def _load(name):
    return json.load(open(os.path.join(ROOT, "runs", name)))


def _ms(r):
    return f"{r['success_rate']:.2f} ± {r['success_std']:.2f}"


def test_headline_table():
    expert = _load("expert_lift_bench.json")["cells"]["nominal"]
    image = _load("eval_bc_image_lift.json")["results"]["nominal"]
    dagger = _load("dagger_image_lift.json")["final"]
    act = _load("eval_bc_act_lift.json")["results"]["nominal"]
    for row in (
        f"| scripted expert (bench ceiling) | true cube pose | IK waypoints | {_ms(expert)} |",
        f"| BC, `ImagePolicy` | image + proprio | 1 action | {_ms(image)} |",
        f"| DAgger, `ImagePolicy` | image + proprio, + 100 relabelled rollouts | 1 action | {_ms(dagger)} |",
        f"| BC, `ACTLite` | image + proprio | chunk of 20 actions | {_ms(act)} |",
    ):
        assert row in README, row


def test_first_sentence():
    act = _load("eval_bc_act_lift.json")["results"]["nominal"]["success_rate"]
    image = _load("eval_bc_image_lift.json")["results"]["nominal"]["success_rate"]
    dagger = _load("dagger_image_lift.json")["final"]["success_rate"]
    assert (f"lifts the cube {act:.2f} of the time (one training seed) where single-step behaviour "
            f"cloning reaches {image:.2f} and DAgger {dagger:.2f}") in FLAT
