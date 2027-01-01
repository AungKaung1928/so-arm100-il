"""README held-out table, real_fit sentence, DAgger numbers and training table match the saved JSONs."""
import importlib.util
import json
import os

from _fresh import fresh, ms as _ms
from so_arm100_il.models import ACTLite
from so_arm100_il.policy import LearnedPolicy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = open(os.path.join(ROOT, "docs", "DETAILS.md")).read()
FLAT = " ".join(README.split())


def _load(name):
    return json.load(open(os.path.join(ROOT, "runs", name)))


def test_heldout_table_matches_evals():
    image, act = _load("eval_bc_image_lift.json")["results"], _load("eval_bc_act_lift.json")["results"]
    lines = README[README.index("| physics | expert (bench) | BC image | ACT |"):].splitlines()[2:]
    rows = {}
    for line in lines:
        if not line.startswith("|"):
            break
        c = [x.strip() for x in line.strip("|").split("|")]
        rows[c[0]] = c[2:]
    assert set(rows) == set(image) == set(act), sorted(rows)
    for k, (ci, ca) in rows.items():
        assert ci == _ms(image[k]), (k, ci, _ms(image[k]))
        assert ca == _ms(act[k]), (k, ca, _ms(act[k]))


def test_headline_rows_match_nominal():
    image, act = _load("eval_bc_image_lift.json")["results"], _load("eval_bc_act_lift.json")["results"]
    assert f"| BC, `ImagePolicy` | image + proprio | 1 action | {_ms(image['nominal'])} |" in README
    assert f"| BC, `ACTLite` | image + proprio | chunk of 20 actions | {_ms(act['nominal'])} |" in README


def test_realfit_sentence():
    r = _load("eval_bc_act_lift_realfit.json")["results"]["real_fit"]
    seeds = " / ".join(f"{s:.2f}" for s in fresh(r)["per_seed"])
    assert f"ACT {_ms(r)} (seeds {seeds})" in FLAT


def test_dagger_numbers():
    d = _load("dagger_image_lift.json")
    learner = " / ".join(f"{i['learner_success']:.2f}" for i in d["iters"])
    assert f"| `ImagePolicy` + DAgger, 5 iterations | lift success, nominal | {_ms(d['final'])} |" in README
    assert f"{round(d['wall_s']):,} s wall" in README
    assert f"per-iteration learner success {learner}" in FLAT


def test_training_table_matches_runs():
    for label, name in (("`ImagePolicy`", "bc_image_lift.json"), ("`ACTLite`", "bc_act_lift.json")):
        r = json.load(open(os.path.join(ROOT, "runs", name)))
        last = r["history"][-1]
        row = (f"| {label} | {r['n_episodes_used']} | {last['epoch']} | {last['train_l1']:.4f} | "
               f"{last['val_l1']:.4f} | {r['wall_s']:.0f} s | {r['threads']} |")
        assert row in README, row


def test_results_summary_rows_match_runs():
    act = _load("eval_bc_act_lift.json")["results"]
    assert f"| `ACTLite` | lift success, `small` cube | {_ms(act['small'])} |" in README
    assert f"| `ACTLite` | lift success, `laggy` / `weak` | {_ms(act['laggy'])} / {_ms(act['weak'])} |" in README
    img, a = _load("bc_image_lift.json"), _load("bc_act_lift.json")
    want = (f"| {img['wall_s']:.0f} s / {img['history'][-1]['val_l1']:.4f} (`ImagePolicy`), "
            f"{a['wall_s']:.0f} s / {a['history'][-1]['val_l1']:.4f} (`ACTLite`) |")
    assert want in README, want


def test_headline_summary_rows_match_evals():
    image, act = _load("eval_bc_image_lift.json")["results"], _load("eval_bc_act_lift.json")["results"]
    d = _load("dagger_image_lift.json")
    lines = README.splitlines()
    assert f"| `ACTLite`, 200 demos, 30 epochs | lift success, nominal | {_ms(act['nominal'])} |" in README
    assert f"| `ImagePolicy`, 200 demos, 30 epochs | lift success, nominal | {_ms(image['nominal'])} |" in README
    assert f"| lift, nominal | {_ms(image['nominal'])} | {_ms(d['final'])} |" in lines


def test_heldout_table_expert_column_matches_bench_copy():
    """Expert column = the bench's scripted-expert lift cells (runs/expert_lift_bench.json, copied with its source commit)."""
    bench = _load("expert_lift_bench.json")
    assert len(bench["source_commit"]) == 40 and len(bench["cells"]) == 7
    lines = README.splitlines()
    for physics, r in bench["cells"].items():
        assert any(l.startswith(f"| {physics} | {_ms(r)} |") for l in lines), physics


def test_record_demos_row_matches_recording_log():
    """runs/recording_log_lift_red.json is the recorder's own log (data/lift_red/recording_log.json, copied unchanged)."""
    r = _load("recording_log_lift_red.json")
    t = r["tasks"]["lift:red"]
    assert (f"| `python -m so_arm100_sim.record` | demonstrations kept | {t['kept']} of {t['attempts']} ({t['kept'] / t['attempts']:.2f}) | "
            f"{t['frames']:,} frames at 20 Hz, {r['wall_s']:.0f} s wall |") in README


def test_transfer_key_point_matches_json():
    act, exp = _load("eval_bc_act_lift.json")["results"], _load("expert_lift_bench.json")["cells"]
    act = {k: fresh(r) for k, r in act.items()}
    cost = lambda d, p: d["nominal"]["success_rate"] - d[p]["success_rate"]
    exp_loss = max(cost(exp, p) for p in ("laggy", "weak"))
    s = (f"laggy costs {cost(act, 'laggy'):.2f} and weak {cost(act, 'weak'):.2f} where the expert loses at most "
         f"{exp_loss:.2f}, the 18 mm wide cube costs ACT {cost(act, 'small'):.2f} against the expert's {cost(exp, 'small'):.2f}, "
         f"noisy costs {cost(act, 'noisy'):.2f} where the expert loses {cost(exp, 'noisy'):.2f}")
    assert s in FLAT, s
    assert f"Heavy costs ACT {cost(act, 'heavy'):.2f} against the expert's {cost(exp, 'heavy'):.2f}" in FLAT


def test_correction_2026_12_28_matches_runs():
    exp = _load("expert_lift_bench.json")["cells"]
    for label, name in (("`ACTLite`", "eval_bc_act_lift.json"), ("`ImagePolicy`", "eval_bc_image_lift.json")):
        old, new = _load(name)["cells_before_2026-12-28"], _load(name)["results"]
        assert (f"| BC, {label} | {_ms(old['heavy'])} | {_ms(new['heavy'])} | "
                f"{_ms(old['small'])} | {_ms(new['small'])} |") in README
    assert f"| {_ms(exp['heavy'])} | 0.73 ± 0.05 | {_ms(exp['small'])} |" in README


def test_dagger_key_point_matches_json():
    bc = fresh(_load("eval_bc_image_lift.json")["results"]["nominal"])
    dg = fresh(_load("dagger_image_lift.json")["final"])
    above = sum(s > max(bc["per_seed"]) for s in dg["per_seed"])
    words = {3: "three", 4: "four", 5: "five"}
    s = (f"{bc['success_rate']:.2f} → {dg['success_rate']:.2f}, {words.get(above, above)} of "
         f"{words[len(dg['per_seed'])]} seeds above BC's best seed")
    assert s in FLAT, s


def test_compounding_error_sentence():
    d = _load("compounding_error.json")["seeds"]
    early = [sum(v["err"][:10]) / 10 for v in d.values()]
    late = [max(v["err"][60:150]) for v in d.values()]
    text = " ".join(README.split())
    assert f"grows from {min(early):.2f}-{max(early):.2f} rad (mean of the first 10 steps)" in text
    assert f"to {min(late):.2f}-{max(late):.2f} rad (max over steps 60-150), {len(d)} evaluation seeds" in text
    assert (f"grows from {min(early):.2f}-{max(early):.2f} rad in the first 10 steps to "
            f"{min(late):.2f}-{max(late):.2f} rad by step 60-150") in text        # Key points
    assert min(late) > 3 * max(early)   # the claim: error compounds
    act = _load("compounding_error_act.json")["seeds"]
    assert list(act) == list(d) == ["1", "2", "3"]
    early = [sum(v["err"][:10]) / 10 for v in act.values()]
    late = [max(v["err"][60:150]) for v in act.values()]
    assert f"grows from {min(early):.2f}-{max(early):.2f} to {min(late):.2f}-{max(late):.2f} rad" in text


def test_chunk_ablation_table_and_rule():
    rows = {(r["chunk"], r["train_seed"]): r for r in _load("chunk_ablation.json")["rows"]}
    assert set(rows) == {(c, s) for c in (1, 20) for s in (0, 1, 2)}
    for (c, s), r in rows.items():
        ev = _load(f"eval_bc_act_lift_c{c}_s{s}.json")["results"]["nominal"]
        assert (r["success"], r["per_eval_seed"]) == (ev["success_rate"], ev["per_seed"])
    diffs = []
    for s in (0, 1, 2):
        a, b = rows[1, s], rows[20, s]
        p, q = a["success"], b["success"]
        two_se = 2 * ((p * (1 - p) + q * (1 - q)) / 100) ** 0.5
        diffs.append(q - p)
        assert q - p > two_se                                       # the decision rule
        assert a["val_l1_first_step"] < b["val_l1_first_step"]      # "points the wrong way"
        assert (f"| {s} | {p:.2f} | {q:.2f} | {q - p:.2f} | {two_se:.2f} | {a['val_l1_first_step']:.3f} | "
                f"{b['val_l1_first_step']:.3f} |") in README
    m = {c: sum(rows[c, s]["success"] for s in (0, 1, 2)) / 3 for c in (1, 20)}
    assert f"| mean | {m[1]:.2f} | {m[20]:.2f} | {m[20] - m[1]:.2f} |" in README
    assert f"{m[20] - m[1]:.2f}, with a range of {min(diffs):.2f} to {max(diffs):.2f} over three" in FLAT
    demo = [_load(f"eval_bc_act_lift_c20_s{s}_demo_scenes.json")["results"]["nominal"]["success_rate"] for s in (0, 1, 2)]
    assert f"score {demo[0]:.2f}, {demo[1]:.2f} and {demo[2]:.2f}, each higher" in FLAT
    assert all(x > rows[20, s]["success"] for s, x in enumerate(demo))


def test_16_seed_table_is_rebuilt_from_the_32_runs():
    spec = importlib.util.spec_from_file_location("merge", os.path.join(ROOT, "kaggle", "merge_multiseed.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    m = M.merge(M.load(os.path.join(ROOT, "runs", "multiseed", "results")), range(16))
    assert m == _load("multiseed_table.json") and not m["missing"]
    section = README[README.index("## 16 training seeds"):README.index("## Chunk-length ablation")]
    for line in M.table(m).splitlines():
        if line.startswith("|"):
            assert line in section, line
    one, twenty = m["arms"]
    a, b = one["per_seed"], twenty["per_seed"]
    for s, (p, q) in enumerate(zip(a, b)):
        assert f"| {s} | {p:.2f} | {q:.2f} | {q - p:+.2f} |" in section
    d, (lo, hi) = m["difference"]["mean"], m["difference"]["ci95"]
    assert m["decision"] == f"chunking helps in this setup, by at least 0.24" and 0.24 <= lo < 0.25
    assert f"Difference {d:+.2f}, 95 % interval {lo:.3f} to {hi:.3f}. **By the rule: {m['decision']}.**" in section
    worse = [(s, p - q) for s, (p, q) in enumerate(zip(a, b)) if q <= p]
    assert [(s, f"{x:.2f}") for s, x in worse] == [(9, "0.03"), (13, "0.06")]
    weak, good = [q for q in b if q < 0.4], [q for q in b if q >= 0.4]
    assert (len(weak), len(good)) == (6, 10)
    assert f"ten at {min(good):.2f} to {max(good):.2f} and six at {min(weak):.2f} to {max(weak):.2f}" in section
    front = open(os.path.join(ROOT, "README.md")).read()
    assert (f"lifts the cube {twenty['mean']:.2f} of the time, averaged over 16 training seeds; the same network with one action "
            f"reaches {one['mean']:.2f}. The 20-action version also trains on 20 future steps and averages its overlapping "
            "predictions while the arm moves (temporal ensembling), so the gain belongs to the whole method, not to the 20 actions "
            f"alone. The average hides two groups: 10 of the 16 runs reach {min(good):.2f} to {max(good):.2f}, "
            f"the other 6 stay at {max(weak):.2f} or below.") in front
    # what the headline names is what the code does: chunk 1 has no ensembler, chunk 20 has one
    assert LearnedPolicy(ACTLite(chunk=20), None).ens.chunk == 20 and LearnedPolicy(ACTLite(chunk=1), None).ens is None
    p = _load("policy_latency.json")["policies"]
    assert f"({p['act']['params']:,} parameters, `ImagePolicy` has {p['image']['params']:,})" in front
    (l1, h1), (l2, h2) = one["ci95"], twenty["ci95"]
    for a, l, h in ((twenty, l2, h2), (one, l1, h1)):
        assert (f"| `ACTLite`, chunk {a['chunk']}, 200 demos, 30 epochs | lift success, nominal | {a['mean']:.2f} "
                f"(95 % interval {l:.2f} to {h:.2f}) | 16 training seeds, 100 fresh scenes per run, Kaggle T4 |") in README
    assert (f"chunk 20 averages {twenty['mean']:.2f} (95 % interval {l2:.2f} to {h2:.2f}), chunk 1 averages {one['mean']:.2f} "
            f"({l1:.2f} to {h1:.2f}). Difference {d:+.2f} ({lo:.3f} to {hi:.3f})") in front


def test_corrections_overlap_and_before_after_table():
    o = _load("scene_overlap.json")
    n0 = sum(k is not None for k in o["matched_demo"]["0"])
    assert f"{n0} of its {len(o['matched_demo']['0'])} episodes start from a recorded demonstration's scene" in FLAT
    c = [str(x) for x in o["scaling_overlap"].values()]
    assert f"{', '.join(c[:-1])} and {c[-1]} of its 50 scenes are among the first 10, 25, 50, 100 and 200" in FLAT
    for label, r in (("BC, `ImagePolicy`", _load("eval_bc_image_lift.json")["results"]["nominal"]),
                     ("DAgger, `ImagePolicy`", _load("dagger_image_lift.json")["final"]),
                     ("BC, `ACTLite`", _load("eval_bc_act_lift.json")["results"]["nominal"])):
        old = f"{r['success_rate']:.2f} ± {r['success_std']:.2f}"
        assert f"| {label} | {old} | {_ms(r)} |" in README, label


def test_details_sentences_restate_the_run_files():
    """Results the page repeats in prose: expert cells, held-out losses, DAgger curve, frames, parameters, loss range."""
    image, act = _load("eval_bc_image_lift.json")["results"], _load("eval_bc_act_lift.json")["results"]
    cells = _load("expert_lift_bench.json")["cells"]
    d, bc, a = _load("dagger_image_lift.json"), _load("bc_image_lift.json"), _load("bc_act_lift.json")
    log, params = _load("recording_log_lift_red.json"), _load("policy_latency.json")["policies"]
    curve = {r["size"]: [x["val_l1"] for x in _load("scaling_image.json")["rows"] if x["size"] == r["size"]]
             for r in _load("scaling_image.json")["rows"]}
    val = {n: f"{sum(v) / len(v):.3f}" for n, v in curve.items()}
    m = lambda r: fresh(r)["success_rate"]
    loss = {k: f"{m(act['nominal']) - m(act[k]):.2f}" for k in act}
    expert = {k: f"{cells['nominal']['success_rate'] - cells[k]['success_rate']:.2f}" for k in cells}
    learner = " / ".join(f"{i['learner_success']:.2f}" for i in d["iters"])
    per_seed = lambda r: " ".join(f"{s:.2f}" for s in fresh(r)["per_seed"])
    count = lambda p: f"{p['params']:,}"
    for want in (
        f"`small` cube | {_ms(act['small'])} | expert {_ms(cells['small'])} on the same cell",
        f"`heavy` cube | {_ms(act['heavy'])} | expert {_ms(cells['heavy'])} on the same cell",
        f"Heavy costs ACT {loss['heavy']} against the expert's {expert['heavy']} (until",
        f"laggy costs {loss['laggy']} and weak {loss['weak']} where the expert loses at most {max(expert['laggy'], expert['weak'])}",
        f"cube costs ACT {loss['small']} against the expert's {expert['small']}, noisy costs {loss['noisy']} where",
        f"(laggy −{loss['laggy']}, noisy −{loss['noisy']}, weak −{loss['weak']})",
        f"Laggy costs {loss['laggy']}, on all four seeds; noisy costs {loss['noisy']}, on all four; weak costs {loss['weak']} with",
        f"{learner}. The aggregate grew from {log['frames']:,} to {d['iters'][-1]['frames_total']:,} frames",
        f"from {m(image['nominal']):.2f} to {m(d['final']):.2f}: per seed {per_seed(d['final'])} against BC's {per_seed(image['nominal'])},",
        f"BC trains {bc['epochs']} epochs from seed {bc['seed']}",
        f"The networks differ too ({count(params['image'])} and {count(params['act'])} parameters)",
        f"val L1 {val[10]} → {val[200]} from 10 to 200 episodes",
        f"from 10 to 200 episodes ({val[10]} to {val[200]})",
        f"vs {_ms(act['nominal'])} nominal, a drop inside",
        f"`ImagePolicy` lifts {m(image['nominal']):.2f} on nominal, `ACTLite` {m(act['nominal']):.2f}.",
        f"expert attempts (0.92), {log['frames']:,} frames",
        f"training, {a['n_episodes_used']} episodes, {a['epochs']} epochs, {a['threads']} threads",
    ):
        assert want in FLAT, want
