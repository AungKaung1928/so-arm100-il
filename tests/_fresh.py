"""Per-seed lists without evaluation seed 0, whose episodes reset to the scenes of the
recorded demonstrations (docs/DETAILS.md, Corrections). Run files from before that correction keep all five seeds."""
import statistics


def fresh(r):
    """{'success_rate', 'success_std', 'per_seed'} over evaluation seeds 1-4."""
    if r.get("seeds") == [1, 2, 3, 4]:                # cells run after 2026-12-23 have no seed 0
        assert len(r["per_seed"]) == 4
        return {k: r[k] for k in ("success_rate", "success_std", "per_seed")}
    assert len(r["per_seed"]) == 5 and r.get("seeds", [0, 1, 2, 3, 4]) == [0, 1, 2, 3, 4]
    p = r["per_seed"][1:]
    return {"success_rate": statistics.mean(p), "success_std": statistics.stdev(p), "per_seed": p}


def ms(r):
    """'mean ± sd' over the fresh seeds; a cell without a per-seed list (the bench expert,
    which is not trained on anything) is printed as saved."""
    r = fresh(r) if r.get("per_seed") else r
    return f"{r['success_rate']:.2f} ± {r['success_std']:.2f}"
