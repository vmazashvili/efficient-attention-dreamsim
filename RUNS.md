# GPU runs: the Colab queue

`notebooks/project.ipynb` → **Runtime → Run all**. The Train cell runs `RUN_QUEUE` (Globals) in the order below.
Every step is idempotent, so after a disconnect, a crash or a used-up GPU quota you press Run all again and the
queue resumes where it stopped. The code is `src/effsim/runner.py`.

## Before the session

1. This branch is merged into `main`: the notebook clones `main`.
2. Colab secret `GITHUB_TOKEN` with notebook access (unchanged since G1).
3. Drive holds `MyDrive/nights224/` (shards + `data.csv`) and `MyDrive/effsim/runs.csv` (B0, B-rel, B1-s1234 rows).
4. Runtime type: T4 GPU. Keep the tab open.

## Order

Times are estimates for a T4 (see "How the times were estimated"); per-session setup (clone, pip, copying the
224 px data to `/content`) comes on top and hasn't been measured (O2). Cumulative is from the start of the queue.

| # | Step | What it does | T4 time | Cumulative |
|---|---|---|---|---|
| 1 | `M-L4-smoke` | Meta on blocks 9–12: heal 2 epochs on the 768 smoke-train images, Stage B 8 epochs on 256 smoke triplets | ~3 min | 0:03 |
| 2 | `P-L4-smoke` | same for Pyra R=2 | ~3 min | 0:06 |
| 3 | `H-L4-smoke` | same for MoH 2+4/10 | ~3 min | 0:09 |
| 4 | `pytest` | full unit-test suite on the Colab environment | ~4 min | 0:13 |
| 5 | `probe:B1-s1234` | per-block probe features of the finished B1 (loaded from its `best.pt`, not retrained) | ~1 min | 0:14 |
| 6 | `timing:224` | Tier C timing sweep at 224 px, all 7 configs, SPEC §8.2 protocol | ~30 min | 0:45 |
| — | **G2 check** | before each full-data run, automatic (see below) | — | — |
| 7 | `M-L4` | Tier A | ~60 min | 1:45 |
| 8 | `M-A12` | Tier A | ~65 min | 2:50 |
| 9 | `P-L4` | Tier A | ~70 min | 4:00 |
| 10 | `P-A12` | Tier A | ~90 min | 5:30 |
| 11 | `H-L4` | Tier A | ~75 min | 6:45 |
| 12 | `H-A12` | Tier A (~125 min if it falls back to gradient checkpointing) | ~95 min | 8:20 |
| 13 | `C1` | capacity control: blocks 9–12 fully trainable, LoRA on qkv in 1–8, no healing | ~65 min | 9:25 |
| 14 | `M-L4-nh` | Meta last-4 without healing | ~55 min | 10:20 |
| 15 | `M-F4` | Meta on blocks 1–4 | ~70 min | 11:30 |

About 11.5 h of T4 time in total, so expect three or four Colab sessions.

Steps 2, 3, 4 and 6 are there because G2 (PLAN.md) gates Tier A. Its conditions are that all three mechanisms
train end-to-end on last-4 without NaN, that the healing loss falls, that the unit tests pass, and that a timing
sweep table exists. Step 5 saves B1's per-block features (SPEC §8.3), which its 9 Dec run predates. Before every
full-data run the runner checks:

- shared: `env/pytest-<commit>.txt` says passed, and `timing/t4-tierc-224.csv` has every `tier_c_timing` config.
  If either is missing, the queue stops with a `GateError` that names it.
- per mechanism: its `-smoke` row is logged with a finite val 2AFC, no NaN in its heal or Stage B history, and the
  last healing epoch's mean loss is below the first step's loss. If one mechanism fails, its runs print `SKIPPED`
  and the rest go on (PLAN.md's G2 fallback). C1 has no mechanism and only needs the shared part.

**Decision for you.** The runner reads G2's "timing sweep table exists" as the 224 px table (`G2_TIMING_RES =
(224,)`). At the §8.2 protocol (200 timed iterations at batch 64 in fp32), 448 px takes about 2 h and 672 px
about 5 h, together about as long as Tier A itself. For the strict reading, set `G2_TIMING_RES = (224, 448, 672)` and put
`timing:448`, `timing:672` after step 6.

## What each step logs, and the number to expect

Each run appends exactly one row to `MyDrive/effsim/runs.csv`, as its last action, and only once: a `run_id` that
is already in the file is skipped. References from the log: B0 val 90.0 / test 90.1, B1-s1234 val 95.1 / test 94.6.
SPEC §8.1: test differences under ~1.5 pp are not interpretable.

| Step | Row in runs.csv | Number to expect |
|---|---|---|
| `*-L4-smoke` | `<id>-smoke`, stage A+B, epochs 8, `val_2afc` on the 128 smoke-val triplets, no test | No target. G2 needs it finite; near 0.5 means the run is broken. The healing loss printed for epoch 2 must be below epoch 1's `first_loss`. `H-L4-smoke` also prints `balance_loss`, which is 0.4 at step 0 while the routers are still zero |
| `pytest` | none; `env/pytest-<commit>.txt` | All pass. On Colab 3 tests skip (the clone has no `data/data.csv`) and the GPU and B-rel tests run |
| `probe:B1-s1234` | none; `features/B1-s1234_probe.npy` | shape (1000, 12, 2, 768) |
| `timing:224` | none; `timing/t4-tierc-224.csv`, 32 rows (8 model passes × fp16/fp32 × batch 1/64) | Baseline fp16 batch 64 near the 180 ms of 9 Dec, and the first and last baseline passes agree (drift check). The script flags any FLOP count more than 2% off `flop_model.py` |
| `M-L4` | `M-L4`, stage A+B, epochs 8, val + test (all / ImageNet / no-ImageNet), `min_per_epoch` | No stated prediction. Read against M-F4 (H2), M-L4-nh (healing) and C1 (capacity) |
| `M-A12` | `M-A12`, A+B | **H5: test below 90.1** (B0) despite healing |
| `P-L4` | `P-L4`, A+B | No 2AFC prediction (H1 is about speed: under 10% FLOPs at 224 px) |
| `P-A12` | `P-A12`, A+B | No 2AFC prediction. H3 (entropy up vs baseline) is tested on the laptop from its saved embeddings |
| `H-L4` | `H-L4`, A+B | **H4: test within ~1 pp of B1**, i.e. ≥ 93.6 |
| `H-A12` | `H-A12`, A+B | No 2AFC prediction; H3 as for P-A12 |
| `C1` | `C1`, stage B | No stated prediction; it is the capacity reference for every X-L4 |
| `M-L4-nh` | `M-L4-nh`, stage B | No stated prediction; the healing ablation against M-L4 |
| `M-F4` | `M-F4`, A+B | **H2: test above M-L4** |

Red flags for any full run: test near 0.5 (collapsed embedding); `best_epoch` 0 (Stage B never beat the
starting model); `nan` in a printed epoch line; Stage B minutes per epoch far off the estimate below.

Per-epoch estimates, to check progress early (Stage B min/epoch; healing min/epoch): M-L4 5.6; 3.5 ·
M-A12 5.4; 6.1 · P-L4 6.4; 4.0 · P-A12 7.8; 8.0 · H-L4 6.6; 4.2 · H-A12 8.4; 8.4 · C1 6.6; — · M-L4-nh 5.6; — ·
M-F4 5.7; 6.3. Each val pass adds about 1 min.

## What lands on Drive (`MyDrive/effsim/`)

```
runs.csv                          run log, append-only
runs/<id>/heal/last.pt            healing checkpoint after every epoch; renamed best.pt when healing ends
runs/<id>/stage_b/last.pt         Stage B checkpoint after every epoch, deleted when the run ends
runs/<id>/stage_b/best.pt         best-val weights (epoch 0 = before Stage B counts), plus the history once finished
runs/<id>/test.json               test 2AFC, written once; a resumed run reuses it instead of scoring test again
embeddings/<id>_test.npy          (1824, 3, 768) fp16 ref/left/right test embeddings, + <id>_test_ids.npy
features/<id>_probe.npy           (1000, 12, 2, 768) fp16 per-block CLS and mean-patch token, data/splits/probe.csv order
configs/<id>.yaml                 run config with the healing and Stage B histories (MoH head usage included)
env/pytest-<commit>.txt           unit-test record for G2
timing/t4-tierc-224.csv           Tier C table; written as .partial and renamed only when the sweep is complete
```

B1-s1234 keeps its older layout (`runs/B1-s1234/best.pt`, no `stage_b/`).

## When something goes wrong

- **Disconnect or quota.** Reconnect and Run all. Healing and Stage B resume from the last finished epoch, and a run
  that already scored test reuses `test.json`. Nothing is logged twice. An unfinished timing sweep starts over,
  since §8.2 wants every model timed in one session.
- **A step raises.** The queue stops there. Fix the cause and Run all; finished steps are skipped.
- **CUDA out of memory in Stage B.** The runner resumes from the epoch checkpoint with gradient checkpointing
  (the same step, about 30% slower) and records `grad_checkpoint: true` in the config. Measured on CPU, H-A12
  stores about 1.6× B1's activations per image and P-A12 1.3×, so these two are the likely ones.
- **No T4.** Training runs anyway (2AFC doesn't depend on the GPU; the `gpu` column records it), but `timing:*`
  refuses to run.
- **Redoing a finished run.** There is no switch for it, on purpose: a logged run has been tested, and testing
  again would break the test-once rule.

## After each session (laptop)

Copy `MyDrive/effsim/runs.csv` over `results/runs.csv` (the Drive file is a superset), `configs/*.yaml` into
`configs/runs/`, and `timing/t4-tierc-224.csv` to `results/`, then commit. Checkpoints, embeddings and features
stay on Drive.

## Not queued

- `B1-s1235`, `B1-s1236`: B1 seeds, only if GPU time allows (SPEC §7.1). Add them to `RUN_QUEUE`.
- `timing:448`, `timing:672`: see the G2 decision above.

## How the times were estimated

FLOPs of one training step (forward and backward) per config, one healing step per image, and one forward per image
were counted with `FlopCounterMode` at this commit. They were scaled by B1's measured 5.76 min/epoch (fp16 training)
and by the 9 Dec baseline timing (761 ms per 64 images in fp32, the precision val and test run in). Healing is
2 epochs over 41,700 unique train images, and val runs 9 times per run.

FLOPs understate memory-bound work (Meta's pooling, MoH's gating) and ignore data loading, so read the estimates
as ±25%. The first full run's `min_per_epoch` replaces them.
