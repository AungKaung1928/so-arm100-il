"""The short README repeats a table and numbers of docs/DETAILS.md, which the other README tests check."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHORT = open(os.path.join(ROOT, "README.md")).read()
DETAILS = open(os.path.join(ROOT, "docs", "DETAILS.md")).read()


def test_short_rows_are_copies():
    rows = [l for l in SHORT.splitlines() if l.startswith("| ") and not l.startswith("| policy |")]
    assert len(rows) == 4
    for l in rows:
        assert l in DETAILS.splitlines(), l


def test_short_seed_span_in_details():
    assert "score 0.12 to 0.92, mean 0.51, on the demonstrations' own scenes" in " ".join(SHORT.split())
    assert "seeds 0.92 / 0.82 / 0.76 vs 0.24 / 0.18 / 0.12" in DETAILS


def test_short_headline_and_protocol_match_runs():
    import json

    def load(name):
        return json.load(open(os.path.join(ROOT, "runs", name)))
    act, train = load("eval_bc_act_lift.json"), load("bc_act_lift.json")
    multi = load("multiseed_table.json")
    assert multi["settings"]["demos"] == train["n_episodes_used"]
    (head,) = [l for l in SHORT.splitlines() if l.startswith("Imitation learning on")]
    assert f"From the same {train['n_episodes_used']} scripted demonstrations, an ACT-style policy" in head
    assert f"Lift on nominal physics, {act['episodes']} episodes × {act['seeds'] - 1} evaluation seeds" in SHORT
    (tail,) = [l for l in SHORT.splitlines() if l.startswith("- Older 20-epoch runs")]
    assert f"at {train['n_episodes_used']} demonstrations `ACTLite` spans" in tail
