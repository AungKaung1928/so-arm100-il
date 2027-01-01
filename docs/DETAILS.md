# so-arm100-il: full write-up

The short version is the [README](../README.md). `tests/test_readme_results.py` and `tests/test_scaling.py` check the numbers here against `runs/`.

## At a glance

Success on `lift` against the number of scripted demonstrations, 3 training seeds (`state`, `image`) and 6 (`act`) × 50 evaluation episodes per cell, 20 epochs; the faint points are the single seeds (`out/scaling_all.png`). This curve is scored on the demonstrations' own scenes ([Corrections](#corrections)):

![success against demonstrations for the three models](../out/scaling_all.png)

Same 200 demonstrations, three ways to learn from them, lift on nominal physics, 100 episodes × 4 evaluation seeds, mean ± sd over seeds, one training seed each:

| policy | input | output | lift success |
|---|---|---|---|
| scripted expert (bench ceiling) | true cube pose | IK waypoints | 0.93 ± 0.02 |
| BC, `ImagePolicy` | image + proprio | 1 action | 0.06 ± 0.01 |
| DAgger, `ImagePolicy` | image + proprio, + 100 relabelled rollouts | 1 action | 0.12 ± 0.07 |
| BC, `ACTLite` | image + proprio | chunk of 20 actions | 0.75 ± 0.03 |

### Results

| method | metric | value | condition |
|---|---|---|---|
| `ACTLite`, chunk 20, 200 demos, 30 epochs | lift success, nominal | 0.48 (95 % interval 0.34 to 0.61) | 16 training seeds, 100 fresh scenes per run, Kaggle T4 |
| `ACTLite`, chunk 1, 200 demos, 30 epochs | lift success, nominal | 0.10 (95 % interval 0.07 to 0.14) | 16 training seeds, 100 fresh scenes per run, Kaggle T4 |
| `ACTLite`, 200 demos, 30 epochs | lift success, nominal | 0.75 ± 0.03 | 100 ep × 4 seeds, one training seed |
| `ImagePolicy`, 200 demos, 30 epochs | lift success, nominal | 0.06 ± 0.01 | same protocol |
| `ImagePolicy` + DAgger, 5 iterations | lift success, nominal | 0.12 ± 0.07 | 200 demos + 100 relabelled rollouts, 5,970 s wall |
| `ACTLite` | lift success, `small` cube | 0.41 ± 0.03 | expert 0.70 ± 0.05 on the same cell |
| `ACTLite` | lift success, `heavy` cube | 0.41 ± 0.04 | expert 0.61 ± 0.04 on the same cell |
| `ACTLite` | lift success, `laggy` / `weak` | 0.64 ± 0.02 / 0.70 ± 0.04 | expert loses at most 0.01 on these |
| `ACTLite`, scaling curve, 200 episodes | lift success, nominal | 0.51 ± 0.36 | 6 training seeds × 50 ep on demonstration scenes, 20 epochs; seeds 0.92 / 0.82 / 0.76 vs 0.24 / 0.18 / 0.12 |
| `ImagePolicy`, scaling curve, 200 episodes | lift success, nominal | 0.05 ± 0.06 | 3 training seeds × 50 ep on demonstration scenes; val L1 0.181 → 0.036 from 10 to 200 episodes |
| `StateMLP`, scaling curve, 200 episodes | lift success, nominal | 0.03 ± 0.01 | proprio only, the floor |
| `python -m so_arm100_sim.record` | demonstrations kept | 200 of 218 (0.92) | 14,487 frames at 20 Hz, 634 s wall |
| training, 200 episodes, 30 epochs, 4 threads | wall / val L1 | 212 s / 0.0339 (`ImagePolicy`), 432 s / 0.1229 (`ACTLite`) | L1 on normalised actions, final epoch |
| Docker image | tests inside | 105 passed, 4 skipped | 3.33 GB, built 2026-12-29 |

### Key points

- **Chunking helps in this setup, and the training seed decides how much.** Same `ACTLite`, same demonstrations, 16 training seeds: chunk 20 lifts 0.48 on average, chunk 1 0.10, and 6 of the 16 chunk-20 runs stay under 0.4 ([all runs](#16-training-seeds)). Chunk 20 also trains on 20 future steps and averages its overlapping predictions at run time, so this is the effect of the whole method, not of the chunk length alone. The published checkpoint's 0.75 is one of the better runs. Closed loop, the single-step `ImagePolicy`'s worst-joint error against the expert grows from 0.11-0.29 rad in the first 10 steps to 1.01-3.73 rad by step 60-150.
- **More demonstrations do not rescue single-step cloning.** The image policy's validation L1 falls fivefold from 10 to 200 episodes (0.181 to 0.036) while its success stays between 0.01 and 0.05, whereas ACT's mean climbs 0.08, 0.24, 0.30, 0.41, 0.51 and has not levelled off at 200.
- **The training seed is a bigger term than the dataset size.** At 200 episodes ACT's six seeds split into 0.92 / 0.82 / 0.76 and 0.24 / 0.18 / 0.12 with nothing between, so the 0.75 in the tables is one training seed and its ± over evaluation seeds understates the real uncertainty; validation L1 ordered the two groups at 200 episodes but not at 50 (L1 0.142 / 0.190 / 0.235 against success 0.76 / 0.04 / 0.44).
- **DAgger helps the single-step policy, but little.** 0.06 → 0.12, three of four seeds above BC's best seed (about two standard errors, one training seed each), yet the per-iteration learner success 0.05 / 0.20 / 0.10 / 0.05 / 0.05 does not climb. The two runs also differ in epochs (30 for BC, 20 per DAgger iteration) and training seed (0 and 5).
- **ACT transfers with real losses, and the heavy and small cubes are the large ones.** Heavy costs ACT 0.34 against the expert's 0.32 (until 2026-12-28 it looked harmless, [correction](#corrections)), laggy costs 0.10 and weak 0.05 where the expert loses at most 0.01, the 18 mm wide cube costs ACT 0.33 against the expert's 0.23, noisy costs 0.07 where the expert loses 0.00, and the `slippery` row is inert in every table on this bench (bit-identical to nominal).

<details><summary><b>Why imitation, the expert in two roles, and the three models</b></summary>

### Why imitation after reinforcement learning on the same bench

The sibling project [`so-arm100-rl`](https://github.com/AungKaung1928/so-arm100-rl)
trains PPO on privileged 25-d state. Imitation is the other route to the
same tasks and the one real arms mostly take: no reward shaping, no
privileged state, a few hundred demonstrations and an image. Running both
on one bench with one success criterion is what makes the comparison mean
something. Here the policy sees what the real SO-ARM100 would see, the 15-d
proprio vector and a 96x128 front-camera image, and nothing else.

**Status: measured.** Recording, training, the held-out physics table, DAgger
and the scaling curve for all three models are filled from their JSONs;
none is typed by hand. Headline: from the same 200 scripted demonstrations
an ACT-style policy with chunks of 20 actions lifts the cube 0.48 of the time on average over
16 training seeds, against 0.10 for the same network with one action (expert 0.93). The 20-action policy also averages overlapping predictions.
In the scaling curve more demonstrations do not help single-step cloning while ACT is still climbing
at 200. The other tables use one training seed, except the scaling curve (three, six
for ACT).

### The expert, twice

The bench's `ScriptedExpert` (IK waypoints on the simulator's true cube
pose) plays two roles:

- **Demonstrator.** The bench's recorder (`python -m so_arm100_sim.record`) keeps its successful episodes
  as a LeRobotDataset v3: proprio, front image, the expert's absolute joint
  targets as the action, an instruction from the bench's training templates.
- **Oracle.** DAgger needs a label at states the learner visits, which a
  human demonstrator cannot give after the fact. The scripted expert can:
  `expert.act()` at any state returns what it would do from there, its phase
  machine advancing on the env's true state. `so_arm100_il/shadow.py` runs
  it in the shadow of the learner, and `tests/test_dagger.py` checks that
  with beta = 1 the labels equal what the expert alone would have done.

Its own success rate, measured by the bench, is the ceiling every learned
policy is compared against; development readings were 1.00 reach, about
0.9 lift / pick_place and 0.8-0.95 push on nominal physics.

### Three models, one loss

| model | input | output | why it is here |
|---|---|---|---|
| `StateMLP` | 15-d proprio | 1 action | the floor: proprioception alone cannot locate the cube |
| `ImagePolicy` | image + proprio | 1 action | a small CNN ending in spatial soft-argmax keypoints, the visuomotor front end that won an earlier pose-regression project on this laptop; keypoints + proprio into an MLP |
| `ACTLite` | image + proprio | chunk of 20 actions | ACT without the CVAE: keypoint tokens + proprio token through a 2-layer encoder, 20 learned queries through a 2-layer decoder; overlapping chunks are temporally ensembled at run time |

All three train with **L1 on normalised actions**. MSE fits the conditional
mean, and when demonstrations are multimodal (two valid grasp yaws, two ways
round a cube) the mean is a third, invalid action. L1 fits the conditional
median, which is one of the modes; it is what ACT trains with. Padded chunk
entries are masked. Normalisation statistics come from the training
episodes only and travel with the checkpoint; the split is by episode, never
by frame. The final epoch is reported, nothing is selected on validation.

</details>

<details><summary><b>Recording, training, and the scaling curve</b></summary>

### Recording and training, measured

`python -m so_arm100_sim.record --root data/lift_red --repo-id local/so_arm100_lift_red --tasks lift:red --episodes 200` kept 200 of 218
expert attempts (0.92), 14,487 frames at 20 Hz,
634 s wall. Failed expert attempts are dropped, so the dataset holds
successes only.

| model | episodes | epoch | train L1 | val L1 | wall | threads |
|---|---|---|---|---|---|---|
| `ImagePolicy` | 200 | 30 | 0.0213 | 0.0339 | 212 s | 4 |
| `ACTLite` | 200 | 30 | 0.0569 | 0.1229 | 432 s | 4 |

L1 is on normalised actions, final epoch, one seed; `ACTLite`'s is the mean
over the 20-step chunk, so the two columns are not comparable across rows.
A val L1 of 0.03 does not mean the policy works: an offline loss is measured
on the expert's own states, and the held-out table below is what counts.

### Scaling curve

**Scaling curve** (`scaling.py`): for sizes 10, 25, 50, 100, 200 episodes
and 3 training seeds each (6 for `act`), train on the first `size` episodes for 20 epochs and
evaluate 50 episodes on one evaluation seed. **That seed was 0, whose 50 episodes
reset to the scenes of the first demonstrations: 10 of them are among the demonstrations at
size 10, 25 at size 25 and 48 from size 50 up. Read the curve as success on
demonstrated scenes; `act` has been re-run on fresh ones at every size, below** ([Corrections](#corrections)). That is lighter than the bench
protocol (100 × 5) and the 30 epochs of the training table above, to keep 15
runs per model affordable on CPU. Same first episodes for every training
seed, so seeds differ only in initialisation and shuffling; a cell is mean ±
sd over the training seeds, so its spread is training variance, not
evaluation noise (at 50 episodes one success is 0.02).

**Plan for the re-run on fresh scenes, written 2026-12-24 before it starts.** Same command, training seeds and data; only
the evaluation seed changes from 0 to 1, whose 50 scenes are not among the demonstrations. `act` first, size 200
first (6 training seeds, about an hour), because that cell is the one quoted elsewhere; then 100, 50, 25 and 10, over
several nights if needed. Output: `runs/scaling_act_fresh.json`. Every finished row is reported and the old rows stay in
their file. Until all five sizes are done no statement about the shape of the curve is made from the new rows. One
evaluation seed of 50 episodes has a standard error of up to 0.07 per row, so single rows are not compared with
the old ones; the 6-seed mean, range and per-seed pairs are listed.

#### The same six networks on fresh scenes

Size 200, run 2026-12-24 (`runs/scaling_act_fresh.json`). The final validation L1 of every seed equals that of the old run to all
stored digits, so these are the same six networks and only the 50 evaluation scenes changed:

| training seed | demonstration scenes (evaluation seed 0) | fresh scenes (evaluation seed 1) | change |
|---|---|---|---|
| 0 | 0.92 | 0.58 | -0.34 |
| 1 | 0.24 | 0.32 | +0.08 |
| 2 | 0.82 | 0.60 | -0.22 |
| 3 | 0.12 | 0.08 | -0.04 |
| 4 | 0.76 | 0.58 | -0.18 |
| 5 | 0.18 | 0.14 | -0.04 |
| mean ± sd | 0.51 ± 0.36 | 0.38 ± 0.24 | -0.12 |

- The three good networks lose 0.18 to 0.34; the three weak ones barely change. The two groups remain: 0.58 to 0.60 and 0.08 to 0.32.
- 0.92 was the score of the best network on scenes it had been trained on. On fresh scenes no 20-epoch run is above 0.60.
- Not shown: how much of the drop is the overlap and how much is that the 50 new scenes may be harder. Each column is one set of 50
  scenes, shared by all six networks.
- Sizes 10 to 100 followed, next section.

#### The whole curve on fresh scenes

Sizes 10 to 100, run 2026-12-24 (`runs/scaling_act_fresh_small.json`); size 200 from the section above. Same command with
`--sizes 10 25 50 100 --seeds 6`. For all 30 runs the final validation L1 equals the old run's to all stored digits: the
same networks, scored on 50 fresh scenes instead of the 50 demonstration scenes.

| episodes | demonstration scenes (evaluation seed 0) | fresh scenes (evaluation seed 1) | change | fresh, training seeds 0 / 1 / 2 / 3 / 4 / 5 |
|---|---|---|---|---|
| 10 | 0.08 ± 0.10 | 0.06 ± 0.05 | -0.02 | 0.16 / 0.02 / 0.06 / 0.04 / 0.06 / 0.02 |
| 25 | 0.24 ± 0.19 | 0.17 ± 0.15 | -0.07 | 0.34 / 0.00 / 0.22 / 0.06 / 0.34 / 0.06 |
| 50 | 0.30 ± 0.28 | 0.22 ± 0.23 | -0.09 | 0.56 / 0.00 / 0.24 / 0.06 / 0.40 / 0.04 |
| 100 | 0.41 ± 0.29 | 0.33 ± 0.26 | -0.08 | 0.74 / 0.18 / 0.46 / 0.04 / 0.44 / 0.12 |
| 200 | 0.51 ± 0.36 | 0.38 ± 0.24 | -0.12 | 0.58 / 0.32 / 0.60 / 0.08 / 0.58 / 0.14 |

- The mean still rises with every step in size on fresh scenes, from 0.06 to 0.38. The steps are smaller than the spread
  over training seeds (sd 0.15 to 0.26 from size 25 up), so no two neighbouring sizes are separated by this run.
- Every size scores lower on fresh scenes, by 0.02 to 0.12. The old curve overstated each point; both curves rise at every step.
- Training seeds 1, 3 and 5 stay at or below 0.18 up to size 100; seeds 0, 2 and 4 carry the rise.
- Not shown: the two columns are two different sets of 50 scenes, so scene overlap and scene difficulty are not separated.
  `state` and `image` were not re-run on fresh scenes.

`nice -n 10 python scaling.py --root data/lift_red --repo-id local/so_arm100_lift_red --task lift:red --model image --sizes 10 25 50 100 200 --seeds 3` → `runs/scaling_image.json`, `out/scaling_image.png`

| episodes | `state` | `image` | `act` |
|---|---|---|---|
| 10 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.08 ± 0.10 |
| 25 | 0.01 ± 0.01 | 0.03 ± 0.01 | 0.24 ± 0.19 |
| 50 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.30 ± 0.28 |
| 100 | 0.02 ± 0.00 | 0.04 ± 0.02 | 0.41 ± 0.29 |
| 200 | 0.03 ± 0.01 | 0.05 ± 0.06 | 0.51 ± 0.36 |

![success against demonstrations for the three models](../out/scaling_all.png)

Measured 2026-09-25 (`state`) and 2026-09-30 (`image`, `act`), 3 training
seeds (`state`, `image`) and 6 (`act`) × 50 episodes per cell; the faint
points in the figure are the single seeds. 90 min wall for the 15 image
runs and 196 min for the 30 ACT runs (seeds 3–5 added the same day with
`--seeds 6`, which resumes and skips the finished rows), most of it
rendering during evaluation (`out/scaling_all.png` from `scripts/plot_scaling.py`).
Per seed:

| episodes | `image` (0 / 1 / 2) | `act` (0 / 1 / 2 / 3 / 4 / 5) |
|---|---|---|
| 10 | 0.00 / 0.00 / 0.02 | 0.28 / 0.08 / 0.04 / 0.00 / 0.04 / 0.02 |
| 25 | 0.02 / 0.04 / 0.02 | 0.34 / 0.06 / 0.38 / 0.08 / 0.50 / 0.10 |
| 50 | 0.00 / 0.00 / 0.06 | 0.76 / 0.04 / 0.44 / 0.12 / 0.40 / 0.06 |
| 100 | 0.04 / 0.06 / 0.02 | 0.82 / 0.12 / 0.54 / 0.22 / 0.62 / 0.14 |
| 200 | 0.02 / 0.00 / 0.12 | 0.92 / 0.24 / 0.82 / 0.12 / 0.76 / 0.18 |

What the curve says:

- **More demonstrations do not rescue single-step cloning.** The image
  policy's validation L1 falls fivefold from 10 to 200 episodes (0.181 to
  0.036, mean over seeds) while its success stays between 0.01 and 0.05.
  The offline loss keeps improving and the closed loop does not: the
  compounding error measured below is not a data-quantity problem at this
  scale. The 200-episode cell (0.05 ± 0.06) agrees with the 100 × 4
  evaluation of the 30-epoch model (0.06 ± 0.01).
- **ACT's mean climbs and has not levelled off at 200.** The mean rises
  0.08, 0.24, 0.30, 0.41, 0.51. That is on demonstration scenes; on
  fresh ones the 200 point is 0.38. Seeds 0 and 2 improve at every step; seed
  3 drops from 0.22 to 0.12 between 100 and 200. Where the mean stops is
  past the largest size measured.
- **The training seed is the biggest term, bigger than the dataset size.**
  At 200 episodes ACT's six seeds split into two groups: 0.92, 0.82, 0.76
  and 0.24, 0.18, 0.12, with nothing between 0.24 and 0.76. The mean of
  0.51 describes neither group. At 50 episodes one success is 0.02 and the
  binomial standard error of a 0.5 rate is 0.07, so an sd of 0.28 there is
  training variance, not evaluation noise. A seed fixes the
  initialisation and the shuffling, and the sizes share them, so the six
  curves are six initialisations, not thirty independent draws. Seeds 1,
  3 and 5 are in the low group at 50, 100 and 200 episodes. The ranking
  against single-step cloning only partly survives: at 100 episodes ACT's
  worst seed is above the image policy's best (0.12 vs 0.06); at 200 they
  tie (0.12 vs 0.12) and at 50 it is below (0.04 vs 0.06). The mean gap
  is large at every size from 25 up.
- **Validation L1 does not reliably pick the good seed.** At 50 episodes
  seeds 0, 1 and 2 have L1 0.142, 0.190 and 0.235 and success 0.76, 0.04
  and 0.44: the middle loss has the worst policy. At 200 episodes the six
  seeds' L1 (0.126 to 0.168) does order the two groups correctly, every
  high-group seed below every low-group one. So the loss carries some
  signal at the largest size and none at 50; six seeds are too few to say
  where that changes. The final epoch is still reported, not the best one
  on validation.
- **What it means for the other tables.** The ACT results below (0.75 on
  nominal, the held-out table) are one training seed at 30 epochs, and
  every other policy here is one training seed too. At 20 epochs this curve puts six seeds of
  the same recipe at 0.12 to 0.92, so the ± over
  evaluation seeds understates the real uncertainty by a wide margin. The
  BC-versus-ACT gap is large enough to survive that; the smaller
  differences in the held-out table (laggy −0.10, noisy −0.07, weak −0.05) may not.

</details>

<details><summary><b>ACT on three CPU backends</b></summary>

`edge/act_backends.py` exports `runs/bc_act_lift.pt` (695k parameters, 20-step chunk) to
ONNX and runs it in PyTorch, ONNX Runtime and OpenVINO on 1 thread, batch 1, image
96x128 fed as float 0-255. Parity over 100 random inputs, then the three backends
interleaved call by call (n = 2,000 each). Measured 2026-11-23 on an Intel Core Ultra 5
225H in WSL2, saved in `runs/act_backends.json` (torch 2.11.0, onnxruntime 1.32.0, openvino 2026.4.1):

| backend | p50 / p99 per chunk | max \|out - PyTorch\| |
|---|---|---|
| PyTorch | 1.953 / 4.259 ms | 0 |
| ONNX Runtime | 0.774 / 1.688 ms | 7.4e-6 |
| OpenVINO | 0.939 / 1.948 ms | 1.2e-5 |

At the 20 Hz control rate one step is 50 ms, so every backend is far inside the budget;
ONNX Runtime is 2.5x faster than PyTorch at this size. For the 450M-parameter SmolVLA
on the same CPU, one chunk takes seconds (so-arm100-vla, edge section).

One control step through `LearnedPolicy.act` (normalisation, forward pass, ensembling), PyTorch,
2 threads, batch 1, n = 2,000 (`scripts/policy_latency.py` → `runs/policy_latency.json`, 2026-12-23):

| policy | parameters | mean / p50 / p99 per step |
|---|---|---|
| `StateMLP` (fresh init) | 71,430 | 0.039 / 0.037 / 0.094 ms |
| `ImagePolicy` | 104,359 | 0.510 / 0.476 / 1.108 ms |
| `ACTLite` | 695,207 | 1.315 / 1.212 / 2.530 ms |

Measured on battery with other jobs on the machine, and repeats moved by more than 2x, so
read these as order of magnitude: the chunked policy costs about 1 ms more per step than the
single-step one, against a 50 ms step.

</details>

<details><summary><b>DAgger and the held-out physics table</b></summary>

**DAgger** (`dagger.py`): beta_i = 0.5 · 0.5^i, 20 rollouts per iteration,
labels from the shadow expert, retrain from scratch on the aggregate (or
`--warm`), 5 iterations. The comparison is BC on the same 200 demonstrations.

`nice -n 10 python dagger.py --root data/lift_red --repo-id local/so_arm100_lift_red --task lift:red --model image --iters 5 --rollouts 20 --out runs/dagger_image_lift.pt`

| | BC, 200 demos | DAgger, 200 demos + 100 relabelled rollouts |
|---|---|---|
| lift, nominal | 0.06 ± 0.01 | 0.12 ± 0.07 |

100 episodes x 4 seeds per cell, mean ± std over seeds. Learner-only success
at the end of each iteration (20 episodes, so ±0.1 is noise):
0.05 / 0.20 / 0.10 / 0.05 / 0.05. The aggregate grew from 14,487 to 25,893
frames. DAgger moves the image policy from 0.06 to 0.12: per seed 0.06
0.09 0.22 0.13 against BC's 0.07 0.05 0.06 0.04, three of four above
BC's best seed, a gap of about two standard errors. Small, and
the per-iteration curve does not climb. It is not a matched comparison
either: BC trains 30 epochs from seed 0, the last DAgger learner 20 epochs
from seed 5, and the training seed alone moves the image policy by 0.12 in
the scaling curve. Why DAgger gains so little was not tested.
5,970 s wall.

**Held-out physics** (`eval_policy.py`): both image policies on every cell
of the bench's `EVAL_PHYSICS`, 100 episodes x 4 seeds each (the expert column: 5). The
demonstrations were recorded on nominal physics, so this is a transfer
table, and the expert's own table from the bench is the reference.

`nice -n 10 python eval_policy.py --ckpt runs/bc_image_lift.pt --task lift:red --out runs/eval_bc_image_lift.json --jobs 4 --budget-min 110`, and the same with `runs/bc_act_lift.pt` → `runs/eval_bc_act_lift.json`. `--budget-min` stops dispatch at the time budget and a rerun skips finished (physics, seed) units, so a long evaluation runs in chunks. These two files hold evaluation seeds 0-4 (`--first-seed 0`, the only choice when they were made), except the `heavy` and `small` cells (seeds 1-4, run again on 2026-12-28 with `--physics heavy small --seeds 4 --first-seed 1`); the tables use seeds 1-4.

| physics | expert (bench) | BC image | ACT |
|---|---|---|---|
| nominal | 0.93 ± 0.02 | 0.06 ± 0.01 | 0.75 ± 0.03 |
| heavy | 0.61 ± 0.04 | 0.04 ± 0.01 | 0.41 ± 0.04 |
| slippery | 0.93 ± 0.02 | 0.06 ± 0.01 | 0.75 ± 0.03 |
| weak | 0.97 ± 0.02 | 0.00 ± 0.00 | 0.70 ± 0.04 |
| laggy | 0.92 ± 0.03 | 0.00 ± 0.00 | 0.64 ± 0.02 |
| noisy | 0.93 ± 0.02 | 0.07 ± 0.01 | 0.68 ± 0.02 |
| small | 0.70 ± 0.05 | 0.01 ± 0.01 | 0.41 ± 0.03 |

Limit of the `noisy` cell: only the six joint angles get noise (0.015 rad). Joint speeds, hand position and camera image stay
exact, so the cell is easier than a real arm with the same joint noise. The expert reads the true state, so the noise does
not reach it and its 0.93 is the nominal result.

Correction 2026-12-31: `real_fit` is a stated setting, not a servo measured on a real arm. It comes from so-arm100-sim's
fit to real recordings, and that fit's joint zero offsets do not match the arm pose in the videos of those recordings.
With likelier offsets, new fits give a lower kp (0.42× on the pick-place data, against the 0.78× used here).
The success rates below stay, because they were measured at the stated setting.

Servo setting from a fit to real SO-100 recordings (`real_fit`: kp 0.78×, joint frictionloss 2.5×, from
so-arm100-sim's real2sim fit; needs so-arm100-sim a6f1691 or later), added 2026-11-21,
`eval_policy.py --ckpt runs/bc_act_lift.pt --physics real_fit --jobs 4` →
`runs/eval_bc_act_lift_realfit.json`: ACT 0.73 ± 0.01 (seeds 0.73 / 0.72 / 0.73 / 0.75)
vs 0.75 ± 0.03 nominal, a drop inside the seed spread. The bench expert scores 0.97 on the
same cell. BC image was not run on it (0.06 on nominal).

Mean ± std over evaluation seeds 1-4, 100 episodes each. What the table says:

- **The chunked policy is far ahead.** Same demonstrations, same image
  encoder, same loss: the single-step `ImagePolicy` lifts 0.06 on nominal,
  `ACTLite` 0.75. The networks differ too (104,359 and 695,207 parameters),
  so this table does not isolate the chunk; the [ablation](#chunk-length-ablation) does, together with the averaging of overlapping chunks. Replaying a recorded episode through the eval env
  reproduces the state to 7e-7 and the rendered frame to 2e-4, and on the
  expert's own trajectory the policy's worst-joint error against the
  demonstration is 0.033 rad median, 0.18 at the 95th percentile (77 steps
  of episode 0), so the pipeline is not the problem. Closed loop, the
  single-step policy's worst-joint error against the expert's own run from
  the same reset grows from 0.11-0.29 rad (mean of the first 10 steps) to
  1.01-3.73 rad (max over steps 60-150), 3 evaluation seeds
  (`scripts/compounding_error.py`, `runs/compounding_error.json`):
  the error compounds, as expected of behaviour cloning. The published `ACTLite`
  on the same 3 scenes grows from 0.04-0.18 to 0.85-3.07 rad
  (`runs/compounding_error_act.json`), so on 3 scenes this distance to one expert
  run does not explain why `ACTLite` succeeds more often.
- **ACT transfers, with real losses.** Laggy costs 0.10, on all
  four seeds; noisy costs 0.07, on all four; weak
  costs 0.05 with two seeds unchanged, which four seeds do not settle. The
  expert loses at most 0.01 on these.
- **The heavy and small cubes cost the most.** Heavy costs ACT 0.34 against
  the expert's 0.32. The expert reads the true pose and loses about as much, so
  this is probably not about seeing the cube. The expert's failures are explained
  [in the bench](https://github.com/AungKaung1928/so-arm100-sim/blob/main/docs/DETAILS.md#why-the-heavy-lift-fails):
  its fixed finger lands on top of the cube during the descent. ACT learned from
  this expert, but its own failures were not examined. Small costs ACT 0.33 against the expert's 0.23. A smaller target in a
  96x128 image may explain the difference; that was not tested.
- **Slippery is inert, in every table on this bench.** Nominal and slippery
  are bit-identical here, for the expert, and in the RL gap tables. The
  bench's `dr.py` scales the cube's friction by 0.3, but MuJoCo takes the
  larger friction of the two contacting geoms, and the fingers and floor
  stay at 1.0, so the contact never changes. The row is kept as measured.
  Fixing it (scale the finger friction too, or set contact `priority`) is
  a new experiment and would be labelled as one.

</details>

<details><summary><b>Experimental: demonstrations from a hand video</b></summary>

`so_arm100_il/human_video.py` + `scripts/hand_to_arm.py`. MediaPipe Hand
Landmarker on an overhead phone video; wrist position → a point in the
spawn box, thumb–index pinch distance → jaw angle and a two-level height;
IK from the bench → joint targets; the targets are **replayed in the
simulator** and the simulator's own images and proprio are what gets
recorded. Said plainly: the video supplies the motion, the simulator
supplies everything the policy sees. It has run on synthetic landmarks
only (`tests/test_human_video.py`); it has not been validated on a real
recording and nothing here claims it works on one. The model file is not
shipped; the script's docstring has the download URL.

</details>

## 16 training seeds

The same comparison with training seeds 0 to 15, chunk 1 and chunk 20 for each seed, 100 fresh scenes per run (25 episodes ×
evaluation seeds 1-4). Training and evaluation ran on Kaggle (T4 GPU, two notebooks) with the laptop's own 200
demonstrations. The plan and the decision rule were written before the first run: [kaggle/PLAN.md](../kaggle/PLAN.md).

| chunk | training seeds | mean success | 95 % interval | lowest / highest run | runs under 0.4 | 95 % interval |
|---|---|---|---|---|---|---|
| 1 | 16 | 0.10 | 0.07 to 0.14 | 0.01 / 0.26 | 16 of 16 | 0.81 to 1.00 |
| 20 | 16 | 0.48 | 0.34 to 0.61 | 0.06 / 0.87 | 6 of 16 | 0.18 to 0.61 |

- Difference +0.38, 95 % interval 0.246 to 0.503. **By the rule: chunking helps in this setup, by at least 0.24.** Chunking means the whole method here, see Limits below.
- Chunk 20 is better for 14 of the 16 seeds. For seeds 9 and 13 it is worse, by 0.03 and 0.06.
- The chunk-20 runs form two groups: ten at 0.63 to 0.87 and six at 0.06 to 0.32, nothing between. No run sits near the average.
- The three laptop seeds below gave 0.58 for chunk 20; the average over 16 is lower. Single seeds cannot be compared
  between the laptop and Kaggle: the same training seed gives another network there.
- Limits: one task on nominal physics in simulation, one small network, 30 epochs. Chunk 20 also trains on 20 future steps and
  averages overlapping chunks at run time (temporal ensembling), and this test does not separate those. With 16 seeds in two groups the intervals are a little too narrow.

<details>
<summary>All 32 runs</summary>

| training seed | chunk 1 | chunk 20 | difference |
|---|---|---|---|
| 0 | 0.13 | 0.73 | +0.60 |
| 1 | 0.01 | 0.63 | +0.62 |
| 2 | 0.16 | 0.70 | +0.54 |
| 3 | 0.02 | 0.14 | +0.12 |
| 4 | 0.05 | 0.71 | +0.66 |
| 5 | 0.09 | 0.32 | +0.23 |
| 6 | 0.12 | 0.63 | +0.51 |
| 7 | 0.26 | 0.87 | +0.61 |
| 8 | 0.03 | 0.63 | +0.60 |
| 9 | 0.09 | 0.06 | -0.03 |
| 10 | 0.09 | 0.69 | +0.60 |
| 11 | 0.07 | 0.67 | +0.60 |
| 12 | 0.02 | 0.07 | +0.05 |
| 13 | 0.16 | 0.10 | -0.06 |
| 14 | 0.25 | 0.64 | +0.39 |
| 15 | 0.12 | 0.14 | +0.02 |

</details>

### Why are 6 runs weak?

What the saved files can and cannot answer. For each chunk-20 run: the loss of the last epoch against lift success.
A pair is one good run (0.4 or more) and one weak run; in the right order means that the weak run has the higher loss.

| chunk-20 runs | loss | good runs | weak runs | pairs in the right order |
|---|---|---|---|---|
| the 16 above (10 good, 6 weak) | training L1 | 0.054 to 0.060 | 0.065 to 0.074 | 60 of 60 |
| | validation L1 | 0.124 to 0.154 | 0.150 to 0.168 | 56 of 60 |
| 16 other runs, same demonstrations and seed numbers (9 good, 7 weak) | training L1 | 0.054 to 0.063 | 0.062 to 0.073 | 62 of 63 |
| | validation L1 | 0.124 to 0.154 | 0.151 to 0.172 | 61 of 63 |

The weak runs fit their own training frames worse, so they stopped at a poorer solution; they are not runs that learned the
demonstrations and then failed only on new scenes. Validation loss is higher in the weak group too, but the groups overlap,
so it cannot sort every run. The split by training loss was found after looking at the first 16 runs. The second set, from
[so-arm100-world-model](https://github.com/AungKaung1928/so-arm100-world-model) (slice 11, the arm without the extra loss),
was trained separately and shows it again: seed 11 lifts 0.67 in the first set and 0.07 in the second, and its training loss
goes from 0.054 to 0.073. This is a link, not a cause: the files do not say what makes a run stop there, and nothing here tests
whether longer training would help. It also holds only between runs of the same network and chunk length: chunk 1 has a much
lower loss (0.016 to 0.018) and lifts less.

Files: `runs/multiseed/results/` (one per run) and `runs/multiseed_table.json`, written by `kaggle/merge_multiseed.py`.
The second set of 16 is `runs/multiseed/second_set.json`.

## Chunk-length ablation

The earlier comparison: 3 training seeds on the laptop, with its own rule. [16 training seeds](#16-training-seeds) replace it as the headline.

`ACTLite` with chunk 1 against chunk 20: same network, 200 demonstrations, 30 epochs, training seeds
0, 1 and 2, each scored on 25 episodes × evaluation seeds 1-4 (100 fresh scenes). A chunk of 1 has nothing to
ensemble, so the comparison is chunking together with temporal ensembling. This rule was written on
2026-12-23 with the cells of training seeds 0 and 1 already known and those of seed 2 still to come:

- **Chunking helps in this setup** if chunk 20 beats chunk 1 for all three training seeds, each time by more than
  two binomial standard errors of the difference between two 100-episode scores.
- Otherwise the result is **not shown**, and is reported as that.
- Every training seed is reported, with the mean over the three. The size of the effect is that mean
  difference and its range; three seeds are too few for more.

Lift success, and the validation L1 of the action for the current step only (normalised units):

| training seed | chunk 1 | chunk 20 | difference | 2 standard errors | first-step val L1, chunk 1 | first-step val L1, chunk 20 |
|---|---|---|---|---|---|---|
| 0 | 0.08 | 0.73 | 0.65 | 0.10 | 0.025 | 0.041 |
| 1 | 0.03 | 0.28 | 0.25 | 0.10 | 0.032 | 0.050 |
| 2 | 0.13 | 0.73 | 0.60 | 0.11 | 0.027 | 0.046 |
| mean | 0.08 | 0.58 | 0.50 | | 0.028 | 0.046 |

- **By the rule, chunking helps in this setup**: every difference is above its two standard errors. The mean difference is
  0.50, with a range of 0.25 to 0.65 over three training seeds.
- The chunk-20 mean of 0.58 is well below the published 0.75, which is one of the better runs. Training seed 1 gives 0.28.
- Validation loss points the wrong way: chunk 1 predicts the current action better for every seed and lifts less.
- Not separated: chunk 20 also trains on 20 future steps and averages overlapping chunks at run time.
- On the demonstration scenes (evaluation seed 0, 50 episodes) the same three chunk-20 models score 0.82, 0.38 and 0.86, each
  higher than on fresh scenes. With 50 episodes no single gap is conclusive.

`scripts/chunk_ablation.py` holds the commands and writes `runs/chunk_ablation.json`.

## Corrections

**2026-12-28, the heavy and small cubes kept the nominal cube's contact fields.** The bench wrote the new mass and size
into the compiled MuJoCo model but did not refresh the fields MuJoCo derives from them (inverse weights, bounding
volumes). Fixed in so-arm100-sim 23fd08a, which `requirements.txt` now pins. Both saved image policies were evaluated again on both cells; nothing was
retrained, and the demonstrations were recorded on nominal physics, which the fault does not touch.

| lift | `heavy` before | `heavy` now | `small` before | `small` now |
|---|---|---|---|---|
| scripted expert | 0.90 ± 0.02 | 0.61 ± 0.04 | 0.73 ± 0.05 | 0.70 ± 0.05 |
| BC, `ACTLite` | 0.76 ± 0.03 | 0.41 ± 0.04 | 0.39 ± 0.06 | 0.41 ± 0.03 |
| BC, `ImagePolicy` | 0.03 ± 0.01 | 0.04 ± 0.01 | 0.01 ± 0.02 | 0.01 ± 0.01 |

"Heavy stays within noise of nominal" was wrong: it came from the fault. The old cells are kept in
`runs/eval_bc_act_lift.json` and `runs/eval_bc_image_lift.json` under `cells_before_2026-12-28`.

**2026-12-23, evaluation seed 0 replayed the demonstrations' scenes.** The recorder resets attempt `k` with seed `k`
(0 to 217), and episode `j` of evaluation seed `s` resets with `s * 10_007 + j`, so evaluation seed 0 starts from
seeds 0 to 99. 94 of its 100 episodes start from a recorded demonstration's scene, same joint state and same
image to the pixel; the other 6 are attempts the expert failed. Seeds 1 to 4 share no scene with the demonstrations
(`scripts/eval_scene_overlap.py`, `runs/scene_overlap.json`). The tables now use seeds 1 to 4 of
the same runs; the run files are unchanged and still hold all five.

| lift, nominal | seeds 0-4, as first published | seeds 1-4 |
|---|---|---|
| BC, `ImagePolicy` | 0.05 ± 0.02 | 0.06 ± 0.01 |
| DAgger, `ImagePolicy` | 0.14 ± 0.07 | 0.12 ± 0.07 |
| BC, `ACTLite` | 0.77 ± 0.05 | 0.75 ± 0.03 |

`noisy` was called within noise of nominal for `ACTLite`; on seeds 1 to 4 it costs 0.07. The scaling curve used
seed 0 only: 10, 25, 48, 48 and 48 of its 50 scenes are among the first 10, 25, 50, 100 and 200 demonstrations, so it
shows success on demonstrated scenes and part of the rise up to 50 may be that overlap growing. For `ACTLite` size 200 was re-run on fresh scenes on 2026-12-24
([comparison](#the-same-six-networks-on-fresh-scenes)) and sizes 10 to 100 after it ([whole curve](#the-whole-curve-on-fresh-scenes)); `state` and `image` were not.
`eval_policy.py`, `scaling.py` and `dagger.py` now start at evaluation seed 1.

**2026-12-23, other claims.** "Chunking is the whole difference" was not supported: the two networks differ in size and
architecture. The key points quoted compounding errors of 0.4-0.5 and 1.1-4.6 rad that no run file held; they now
quote `runs/compounding_error.json`, measured again on evaluation seeds 1 to 3 because seed 0 is a demonstration scene. `scripts/record_demos.py` failed after the documented install and the docs
now call the recorder as a module.

## Reproducing

```
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e ".[dev]"
./verify.sh
```

Python ≥ 3.12 (lerobot). `MUJOCO_GL=glfw` with a display or `egl`/`osmesa`
headless for anything that renders. `docker build -t so-arm100-il . && docker run --rm so-arm100-il`
runs the tests that need no GL context. Image built on 2026-12-29 and its default command passed inside it (105 tests passed, 4 skipped), image size 3.33 GB.

Write trial runs under `runs/trial/`, which git ignores: `--out runs/trial/my_eval.json`.

The test suite includes an end-to-end smoke: record three 8-step episodes
through the bench recorder, train all three models for two epochs, evaluate
each for one episode. About a minute.

<details><summary><b>Limits, stated</b></summary>

- Simulation only, scripted demonstrations only. A policy that imitates an
  IK script inherits the script's failure modes and none of a human's.
- The `state` model is a floor, not a contender: proprioception cannot see
  the cube.
- Rendering is software GL at about 20 ms per frame here, which is what
  bounds image-policy evaluation, not the models.
- `ACTLite` has no CVAE; on near-deterministic scripted demonstrations
  there is little for a latent to encode, and that is an assumption until
  `--cvae` exists (see `docs/ISSUES.md`).
- The human-video path is unvalidated on real video.

</details>
