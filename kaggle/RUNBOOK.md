# Runbook: 32 training runs on Kaggle

Status: done on 2026-12-28 in two T4 sessions of 8 training seeds each, result at the end of [PLAN.md](PLAN.md). What it measures and how it is decided: [PLAN.md](PLAN.md).

## First decide: is it worth it?

It costs an estimated 2 to 6 hours of the 30 free GPU hours of one week, and about 10 minutes of clicking.

| Choice | Cost | You get |
|---|---|---|
| GPU session (T4 x2) | 2 to 6 h of GPU quota (estimate) | an average and a failure rate over 16 training seeds |
| CPU session | no GPU quota, about 18 h in two sessions (estimate) | the same |
| Do not run | nothing | three seeds: they show that runs differ a lot, not how often a run fails |

It is worth it if the chunk-20 result stays the headline of this repository. It is not if another project needs the
GPU hours that week: the CPU session gives the same table.

## Before the clicks (laptop)

1. The branch with this folder must be on GitHub, because the notebook downloads the code from there. Check that this
   page opens: `https://github.com/AungKaung1928/so-arm100-il/commit/<commit>`. The commit is in the second code cell
   of `kaggle/multiseed.ipynb`, after `git checkout`.
2. Optional, about 3 minutes: `python kaggle/preflight.py` runs a tiny version of everything on the CPU.

If the code changes later, commit it and run `python kaggle/make_notebook.py --rev <new commit>`. A test fails if you forget.

## Clicks

1. Open kaggle.com and sign in. The account needs a verified phone number, or GPU and Internet stay grey.
2. **Create -> New Notebook**, then **File -> Import Notebook**, and upload `kaggle/multiseed.ipynb`.
3. Right panel, **Session options**: Accelerator **GPU T4 x2** (one GPU is used), or **None** for the CPU session. Internet **on**.
   **Add Input** -> the private dataset with the laptop's demonstrations (the `data/lift_red` folder as a zip). The notebook
   checks its SHA-256 and stops at any other data.
4. **Save Version -> Save & Run All (Commit)**. You can close the browser.
   Do not use the normal "Run All": an idle session is stopped and its files are lost.

Shorter sessions: `python kaggle/make_notebook.py --rev <commit> --train-seeds 0 1 2 3 4 5 6 7 --out part_a.ipynb` writes a
notebook for some of the seeds. Use the same accelerator for all parts and put all `results` files into one folder before the merge.

## Look at it after about 30 minutes

Open the running version and read the log.

| Line | Good | Bad |
|---|---|---|
| `GL:` | contains `NVIDIA` or `Tesla` | `llvmpipe` on a GPU session: it still works, but the evaluation is slow |
| `trained c1_s0 [x min]` | a few minutes per run on a GPU | nothing after 1 h: stop it and read the error |
| `about N min left` | appears with each evaluation unit | |

If a GPU session draws with `llvmpipe` and trains slowly, stop it and use the CPU session: it saves the quota.

## When it ends

Open the version, **Output** tab.

- The last lines say **all runs finished**: download `multiseed_table.json` and the folder `multiseed/results`.
- They say **time budget spent**: open the notebook editor, **Add Input -> Your Work -> Notebooks**, choose this
  notebook (its newest version), and do step 4 again with the **same accelerator**. It continues where it stopped.
  When you do this a second time, remove the old input first.

Then on the laptop, in the repository:

```
mkdir -p runs/multiseed && cp -r <download>/results runs/multiseed/
python kaggle/merge_multiseed.py runs/multiseed/results --out runs/multiseed_table.json
```

The script prints the table and the decision of PLAN.md. It gives no decision while runs are missing.

## If it fails

| Message | Cause | Do |
|---|---|---|
| second cell stops at `git clone` or `pip` | Internet is off | turn it on, run again |
| `git checkout` fails | the commit is not on GitHub | step 1 of "Before the clicks" |
| `not the laptop's demonstrations` | the dataset is another recording | attach the right one |
| `was made with other settings` | another accelerator or another commit than the first session | use the first one again |
| `attach only the newest output` | two old outputs are attached | remove the older one |
| `no GL backend` | no renderer works | nothing was computed; keep the log |
| session killed at 12 h | a unit took far longer than expected | nothing is saved; lower `BUDGET_HOURS` in the first cell |

## Tested, and not tested

Tested on a laptop CPU: recording, training, evaluation in 2 processes, stopping, continuing and merging with 2 seeds,
4 demonstrations, 1 epoch and 2 episodes per run, without a display (EGL, software rendering).

**Not tested**, because it needs Kaggle: training on a GPU (`device="cuda"`), rendering on an NVIDIA GPU, several
processes drawing on one GPU, the CUDA build of torch on Kaggle's driver, the apt fallback, and attaching an old output.
