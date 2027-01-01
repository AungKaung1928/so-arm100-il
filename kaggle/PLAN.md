# Plan: does chunking help, and how often does a training run fail?

Written before the code and before any run. Changes before the first run are dated at the end.

## Question

`ACTLite` with chunk 20 is quoted with one training seed. Retraining it with other seeds gave very different
success rates, so one number, or three, cannot answer:

1. How much does action chunking (20 against 1) change lift success, averaged over training seeds?
2. How often does a chunk-20 training run end under 0.4 success?

## Design

| | |
|---|---|
| Arms | `ACTLite` with chunk 1 and with chunk 20; nothing else differs |
| Training seeds | 0-15 in both arms, 32 runs. Fixed now; no seeds are added after looking at a result |
| Data | 200 kept demonstrations of `lift:red`, recorder seed 0, front camera 96 x 128, recorded once and used by all runs |
| Training | 30 epochs, batch 64, lr 1e-3, 80/20 split by episode, final epoch kept (the defaults of `train_bc.py`) |
| Evaluation | nominal physics, evaluation seeds 1-4, 25 episodes each = 100 per run. Seed 0 is left out: it repeats the scenes of the demonstrations |
| Unit of analysis | the training run. The 100 episodes of a run give one success rate |

## Metric

- Mean success per arm over training seeds, with a 95 % percentile bootstrap interval that resamples training seeds.
- Difference chunk 20 - chunk 1, same bootstrap. The two arms of a seed are resampled together, because the seed also
  picks the same train/validation split for both.
- Share of runs under 0.4, with a 95 % Wilson interval.

## Decision rule

Applied by `merge_multiseed.py` only when all 32 results exist.

| 95 % interval of the difference | Conclusion |
|---|---|
| lower end above 0.10 | chunking helps in this setup, by at least the lower end |
| lower end between 0 and 0.10 | chunking helps, the size is uncertain |
| contains 0 | no difference shown |
| upper end below 0 | chunking hurts |

Whatever the outcome, the mean over training seeds and the share under 0.4 replace the single-seed number as the
headline. The best seed is never quoted alone.

The three-seed ablation in `docs/DETAILS.md` has its own rule, written for training seeds 0-2 on the laptop. This
experiment does not change that rule or its result; it answers the size and the failure share, which three seeds cannot.
The seeds 0-2 are repeated here because both arms must come from one machine and one set of demonstrations.

## Why 16 seeds

With a standard deviation over training seeds near 0.36 (the six 200-demonstration runs of the scaling curve), the 95 %
half-width of a mean is about 0.25 with 8 seeds, 0.18 with 16 and 0.12 with 32. For a failure share near one half, the
Wilson half-width is about 0.28, 0.22 and 0.16. The difference between the arms would probably show with 8 seeds; the
failure share needs more. 16 fits in one session by the estimate below, 32 may not.

## Cost

Measured 2026-12-23 on the laptop, 2 threads, **while two other trainings were running**, headless EGL with software rendering:

| Step | Measured |
|---|---|
| One training epoch, chunk 1 / chunk 20 | 41 s / 60 s |
| One evaluation episode, chunk 1 / chunk 20 (5 episodes each, 1 thread) | 23 s / 17 s |
| Share of the evaluation spent rendering | 94 % / 93 % |

So the slow part is drawing the camera image in software, about 0.14 s per frame. A GPU helps the evaluation at least as
much as the training, if MuJoCo renders on it through EGL.

**Estimates** (not measured; they assume a Kaggle CPU core is as fast as a busy laptop core, and 4 cores):

| | GPU session | CPU session |
|---|---|---|
| Record 200 demonstrations, once | up to 0.6 h | 0.6 h |
| Train 32 runs | about 1 h **if** a run takes 2 min (a guess, no GPU timing exists) | 13 h at the measured 2-thread speed |
| Evaluate 3,200 episodes, 4 processes | 4.5 h with software rendering, well under 1 h with GPU rendering | 4.5 h |
| Total | 2 to 6 h, one session | 18 h, two sessions, no GPU quota |

Limits to check on Kaggle before the run: 12 h per session, 30 h of GPU per week, 20 GB of saved output.

## What the result cannot show

- Anything beyond lifting the red cube in this simulator on nominal physics. No real arm, no other task.
- That chunking works in general: one small model, one dataset, 30 epochs. Chunk 1 might profit from other settings.
- Why a run fails. A seed fixes the initial weights, the batch order and the split together.
- Laptop numbers cannot be pooled in: the demonstrations are recorded again with another renderer, and training runs on
  other hardware.
- Which part of chunking helps. Chunk 20 also changes the loss (20 future steps) and averages overlapping chunks at
  run time, which chunk 1 cannot do.
- With 16 seeds a bootstrap interval is somewhat too narrow, more so when the runs fall in two groups.

## Changes before the first run

**2026-12-28, before any run of the experiment.** Question, arms, seeds, metric and decision rule are unchanged.

- **Demonstrations: the laptop's own 200 episodes (14,487 frames), as a private Kaggle dataset, instead of recording them
  again.** An earlier experiment on the same data (slice 11 of `so-arm100-world-model`) found that a Kaggle GPU machine
  records 14,537 frames: a rounding difference between processors grows after the first contact. The notebook compares the
  SHA-256 of all states, actions and decoded images with the laptop's and stops if it differs.
- **Bench correction of 2026-12-28 (`so-arm100-sim` 23fd08a), included in the pinned commit.** It changes the heavy and the
  small cube. For nominal physics, the only condition here, 485 model arrays were compared before and after the new code:
  two differ, `geom_rbound` and `dof_length`, by 3.5e-18. The demonstrations were recorded with nominal physics too.
- **Several notebooks, a few training seeds each.** Both arms of a seed always run in the same notebook, so the paired
  difference never crosses machines. All 32 runs use one machine type, GPU or CPU.
- **Smoke test first**, training seed 99, both arms at full length. It is not part of the result. GPU or CPU is chosen by
  time and free sessions only.
- **What is already known.** Slice 11 trained this network with chunk 20 on the same demonstrations, 16 training seeds, on
  Kaggle CPUs: mean 0.46, 7 of 16 runs under 0.4. So the chunk-20 arm is close to a repetition, and its result is
  not a surprise. The chunk-1 arm over 16 seeds, and the paired difference, are new.
- **Machine chosen by time only: GPU (T4) for all 32 runs, in two notebooks with 8 training seeds each (0-7 and 8-15).** The smoke
  test took 15 min per run on the T4 (2 min of training, 13 min of evaluation, drawn by the software renderer) and 29 min on
  the CPU machine (17 and 12 min), where only one session was free.
- **The smoke test also showed a limit.** Training seed 99 with chunk 20 lifted 0.66 on the CPU machine and 0.33 on the T4, from
  the same demonstrations and code. So a training seed does not fix the result across machines, and single seeds here
  cannot be compared with the laptop's runs or with slice 11; only averages over seeds can.

## Result

**2026-12-28, all 32 runs finished.** Chunk 1 mean 0.10, chunk 20 mean 0.48, difference +0.38 (95 % interval 0.246 to 0.503), 6 of 16
chunk-20 runs under 0.4. By the rule: chunking helps in this setup, by at least 0.24. Table and limits:
[docs/DETAILS.md](../docs/DETAILS.md#16-training-seeds). "Nothing else differs" in the design table means no other setting: the loss over 20 steps and the
averaging of overlapping chunks come with chunk 20, as the section above says.

The runs used commit 54aa323 (`git_commit` in every result file). After them only the wording of the decision changed: "at least" is
now rounded down (the lower end is 0.2456; the first text said 0.25). The notebook now pins the commit with that change.
