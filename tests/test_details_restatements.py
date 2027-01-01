"""Results that docs/DETAILS.md repeats in prose (key points, scaling curve, DAgger), against the run files."""
import json
import os
import statistics as st

from _fresh import fresh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "docs", "DETAILS.md")) as f:
    FLAT = " ".join(f.read().split())


def _load(name):
    with open(os.path.join(ROOT, "runs", name)) as f:
        return json.load(f)


def _curve(*files, key="success"):
    """{size: [value of training seed 0, 1, ...]}"""
    rows = sorted((r["size"], r["seed"], r[key]) for f in files for r in _load(f)["rows"])
    return {n: [v for m, _, v in rows if m == n] for n in sorted({r[0] for r in rows})}


OLD, NEW = _curve("scaling_act.json"), _curve("scaling_act_fresh_small.json", "scaling_act_fresh.json")
IMAGE, LOSS = _curve("scaling_image.json"), _curve("scaling_act.json", key="val_l1")
HIGH, LOW = (0, 2, 4), (1, 3, 5)      # the two groups of training seeds the text names


def _has(*wanted):
    for w in wanted:
        assert w in FLAT, w


def test_16_seed_result_in_the_key_points_and_the_intro():
    one, twenty = _load("multiseed_table.json")["arms"]
    n, bad = twenty["n_train_seeds"], twenty["runs_under_0.4"]
    act = fresh(_load("eval_bc_act_lift.json")["results"]["nominal"])["success_rate"]
    expert = _load("expert_lift_bench.json")["cells"]["nominal"]["success_rate"]
    assert (one["chunk"], twenty["chunk"]) == (1, 20)
    _has(f"{n} training seeds: chunk 20 lifts {twenty['mean']:.2f} on average, chunk 1 {one['mean']:.2f}, and {bad} of the {n} "
         f"chunk-20 runs stay under 0.4 ([all runs](#{n}-training-seeds)). Chunk 20 also trains on 20 future steps and averages its "
         "overlapping predictions at run time, so this is the effect of the whole method, not of the chunk length alone. "
         f"The published checkpoint's {act:.2f} is one",
         f"chunks of 20 actions lifts the cube {twenty['mean']:.2f} of the time on average over {n} training seeds, "
         f"against {one['mean']:.2f} for the same network with one action (expert {expert:.2f}).")


def test_fresh_scene_sentences():
    lost = [OLD[200][s] - NEW[200][s] for s in HIGH]
    assert max(abs(OLD[200][s] - NEW[200][s]) for s in LOW) < min(lost)
    mean, sd = {n: st.mean(v) for n, v in NEW.items()}, [st.stdev(NEW[n]) for n in (25, 50, 100, 200)]
    drop = [st.mean(OLD[n]) - mean[n] for n in NEW]
    means = list(mean.values())
    assert means == sorted(means) and max(b - a for a, b in zip(means, means[1:])) < min(sd)
    low = max(NEW[n][s] for n in NEW if n <= 100 for s in LOW)
    _has(f"The three good networks lose {min(lost):.2f} to {max(lost):.2f};",
         f"The two groups remain: {min(NEW[200][s] for s in HIGH):.2f} to {max(NEW[200]):.2f} and "
         f"{min(NEW[200]):.2f} to {max(NEW[200][s] for s in LOW):.2f}.",
         f"{max(OLD[200]):.2f} was the score of the best network",
         f"On fresh scenes no 20-epoch run is above {max(NEW[200]):.2f}.",
         f"on fresh scenes, from {means[0]:.2f} to {means[-1]:.2f}.",
         f"(sd {min(sd):.2f} to {max(sd):.2f} from size 25 up)",
         f"Every size scores lower on fresh scenes, by {min(drop):.2f} to {max(drop):.2f}.",
         f"Training seeds 1, 3 and 5 stay at or below {low:.2f} up to size 100;",
         f"on fresh ones the 200 point is {means[-1]:.2f}.")


def test_scaling_curve_prose():
    image = {n: st.mean(v) for n, v in IMAGE.items()}
    val = {n: st.mean(v) for n, v in _curve("scaling_image.json", key="val_l1").items()}
    for s in (0, 2):
        by_size = [v[s] for v in OLD.values()]
        assert by_size == sorted(by_size)
    top, bottom = (sorted((OLD[200][s] for s in g), reverse=True) for g in (HIGH, LOW))
    for n in (50, 100, 200):
        assert max(OLD[n][s] for s in LOW) < min(OLD[n][s] for s in HIGH)
    assert max(LOSS[200][s] for s in HIGH) < min(LOSS[200][s] for s in LOW)      # "does order the two groups correctly"
    a, b, c = (f"{x:.3f}" for x in LOSS[50][:3])
    _has(f"falls fivefold from 10 to 200 episodes ({val[10]:.3f} to {val[200]:.3f}, mean over seeds)",
         f"while its success stays between {min(image.values()):.2f} and {max(image.values()):.2f}. The offline",
         f"{bottom[0]:.2f} and {top[-1]:.2f}. The mean of {st.mean(OLD[200]):.2f} describes neither group.",
         f"so an sd of {st.stdev(OLD[50]):.2f} there",
         f"best ({min(OLD[100]):.2f} vs {max(IMAGE[100]):.2f}); at 200 they tie ({min(OLD[200]):.2f} vs {max(IMAGE[200]):.2f}) "
         f"and at 50 it is below ({min(OLD[50]):.2f} vs {max(IMAGE[50]):.2f}).",
         f"seeds 0, 1 and 2 have L1 {a}, {b} and {c} and success {OLD[50][0]:.2f}, {OLD[50][1]:.2f} and {OLD[50][2]:.2f}: the middle",
         f"the six seeds' L1 ({min(LOSS[200]):.3f} to {max(LOSS[200]):.3f}) does order",
         f"the same recipe at {min(OLD[200]):.2f} to {max(OLD[200]):.2f},",
         f"moves the image policy by {max(IMAGE[200]) - min(IMAGE[200]):.2f} in the scaling curve.")


def test_run_times_of_the_curves_and_dagger():
    minutes = {m: sum(r["wall_s"] for r in _load(f"scaling_{m}.json")["rows"]) / 60 for m in ("image", "act")}
    count = {m: len(_load(f"scaling_{m}.json")["rows"]) for m in minutes}
    d = _load("dagger_image_lift.json")
    _has(f"{minutes['image']:.0f} min wall for the {count['image']} image runs and {minutes['act']:.0f} min for the {count['act']} ACT runs",
         f"200 demos + 100 relabelled rollouts, {d['wall_s']:,.0f} s wall")
    assert FLAT.count(f"{d['wall_s']:,.0f} s wall") == 2


def test_heldout_and_seed_bullets():
    act, cells = _load("eval_bc_act_lift.json")["results"], _load("expert_lift_bench.json")["cells"]
    m = lambda r: fresh(r)["success_rate"]
    loss = {k: m(act["nominal"]) - m(act[k]) for k in ("heavy", "small")}
    expert = {k: cells["nominal"]["success_rate"] - v["success_rate"] for k, v in cells.items()}
    one, twenty = (a["per_seed"] for a in _load("multiseed_table.json")["arms"])
    diff = [b - a for a, b in zip(one, twenty)]
    laptop = st.mean(r["success"] for r in _load("chunk_ablation.json")["rows"] if r["chunk"] == 20)
    _has(f"cost the most.** Heavy costs ACT {loss['heavy']:.2f} against the expert's {expert['heavy']:.2f}.",
         f"Small costs ACT {loss['small']:.2f} against the expert's {expert['small']:.2f}.",
         f"The expert loses at most {max(expert['laggy'], expert['weak'], expert['noisy']):.2f} on these.",
         f"reach it and its {cells['noisy']['success_rate']:.2f} is the nominal result.",
         f"better for {sum(d > 0 for d in diff)} of the {len(diff)} seeds. For seeds 9 and 13 it is worse, by {-diff[9]:.2f} and {-diff[13]:.2f}.",
         f"The three laptop seeds below gave {laptop:.2f} for chunk 20;")
