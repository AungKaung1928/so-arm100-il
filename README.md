# so-arm100-il

[![ci](https://github.com/AungKaung1928/so-arm100-il/actions/workflows/ci.yml/badge.svg)](https://github.com/AungKaung1928/so-arm100-il/actions/workflows/ci.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](.github/workflows/ci.yml)

Imitation learning on the [SO-ARM100 MuJoCo bench](https://github.com/AungKaung1928/so-arm100-sim). From the same 200 scripted demonstrations, an ACT-style policy that predicts 20 actions at a time lifts the cube 0.48 of the time, averaged over 16 training seeds; the same network with one action reaches 0.10. The 20-action version also trains on 20 future steps and averages its overlapping predictions while the arm moves (temporal ensembling), so the gain belongs to the whole method, not to the 20 actions alone. The average hides two groups: 10 of the 16 runs reach 0.63 to 0.87, the other 6 stay at 0.32 or below.

<img src="out/scaling_all.png" width="720" alt="Lift success against the number of scripted demonstrations for the state, image and ACT-style models, with single training seeds as faint points">

Lift on nominal physics, 100 episodes × 4 evaluation seeds, mean ± sd over seeds, one training seed each. The rows differ in more than the method: `ACTLite` is also a larger network (695,207 parameters, `ImagePolicy` has 104,359), and DAgger used another training seed and 20 epochs per round instead of 30.

| policy | input | output | lift success |
|---|---|---|---|
| scripted expert (bench ceiling) | true cube pose | IK waypoints | 0.93 ± 0.02 |
| BC, `ImagePolicy` | image + proprio | 1 action | 0.06 ± 0.01 |
| DAgger, `ImagePolicy` | image + proprio, + 100 relabelled rollouts | 1 action | 0.12 ± 0.07 |
| BC, `ACTLite` | image + proprio | chunk of 20 actions | 0.75 ± 0.03 |

Training variability of `ACTLite`:

- 16 training seeds, 100 fresh scenes each: chunk 20 averages 0.48 (95 % interval 0.34 to 0.61), chunk 1 averages 0.10 (0.07 to 0.14). Difference +0.38 (0.246 to 0.503), so by the [rule written before the runs](kaggle/PLAN.md#decision-rule) chunking helps in this setup, by at least 0.24 ([all 32 runs](docs/DETAILS.md#16-training-seeds)). Chunking here is three things together: 20 steps in the loss, 20 actions per prediction, and the averaging of overlapping predictions. These runs do not separate them. They were trained and evaluated on Kaggle (T4 GPU); every other number here comes from a laptop CPU.
- The same 32 runs with plots and a check of every number, in simple words: [notebook on Kaggle](https://www.kaggle.com/code/kaugmyat/one-action-or-twenty-action-chunking).
- Earlier laptop runs with 3 training seeds gave 0.58 for chunk 20 and 0.08 for chunk 1 ([table](docs/DETAILS.md#chunk-length-ablation)).
- Older 20-epoch runs: at 200 demonstrations `ACTLite` spans 0.08 to 0.60 across 6 training seeds on fresh scenes, mean 0.38. The same six networks score 0.12 to 0.92, mean 0.51, on the demonstrations' own scenes ([comparison](docs/DETAILS.md#the-same-six-networks-on-fresh-scenes)).
- The 20-epoch scaling curve of `ACTLite` on fresh scenes, 6 training seeds per size: mean 0.06, 0.17, 0.22, 0.33, 0.38 for 10, 25, 50, 100, 200 demonstrations, against 0.08, 0.24, 0.30, 0.41, 0.51 on the demonstrations' own scenes ([table](docs/DETAILS.md#the-whole-curve-on-fresh-scenes)).
- The training seed changes the result more than the evaluation seeds do. The 0.75 in the table is one run, not the average.

Correction 2026-12-23: evaluation seed 0 reset to the scenes of the demonstrations (94 of its 100 episodes matched one), so the table uses seeds 1 to 4. With all 5 seeds the three learned rows read 0.05, 0.14 and 0.77. The scaling figure was scored on seed 0; `ACTLite` has since been re-run on fresh scenes at every size (key point above) ([details](docs/DETAILS.md#corrections)).

Held-out physics, the scaling curve and what failed: [docs/DETAILS.md](docs/DETAILS.md). Walkthrough: https://aungkaung1928.github.io/projects/so-arm100.html

## Quick start

Linux, Python 3.12+ (lerobot; Ubuntu: the `python3-venv` package). No GPU is needed for anything on this page; only the 32 runs above used one (Kaggle T4).

```bash
git clone <this repo URL>
cd so-arm100-il
python3 -m venv .venv && . .venv/bin/activate                                    # first time only
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu  # first time only
pip install -r requirements.txt && pip install -e ".[dev]"                       # first time only
python -m pytest tests             # 113 passed, 1 skipped in ~20 s (the skip needs the recorded demonstrations), including a record-train-evaluate smoke
```

Recording, training, evaluation and Docker: [docs/DETAILS.md#reproducing](docs/DETAILS.md#reproducing).

## How it works

1. `python -m so_arm100_sim.record`: the bench's scripted expert records demonstrations in LeRobot format.
2. Three models, one L1 loss: `StateMLP` (proprio only, the floor), `ImagePolicy` (image + proprio, one action), `ACTLite` (chunk of 20 actions).
3. DAgger relabels the image policy's own rollouts with the scripted expert.

## License

MIT, see LICENSE. The bench and its vendored arm model carry their own licences.
