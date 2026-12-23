"""Record scripted-expert demonstrations: the bench's recorder under a local name.

    python -m so_arm100_sim.record --root data/lift_red --repo-id local/so_arm100_lift_red \
        --tasks lift:red --episodes 200

is the same command and the one the docs use; every argument here is forwarded to it.
The recorder keeps successful expert episodes only and samples instructions from the
training templates.
"""
from so_arm100_sim.record import main

if __name__ == "__main__":
    main()
