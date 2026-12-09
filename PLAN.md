# Plan — Project 1

Design lives in `docs/SPEC.md`. This file is the schedule, the gates and the checklist.
Off days are Mon–Wed (~3 h), work days Thu–Sun (~90 min). Through December the project
gets **one off-day block per week**; GPU runs go in the background while other work happens.

## Gates (hard — do not start the next phase until the gate passes)

| Gate | Date | Pass condition | If it fails |
|---|---|---|---|
| G1 | Wed 9 Dec | B0 = 90.1 ± 0.5 · B-rel = 94.6 ± 0.3 · B1 seed 1 = 94.6 ± 1.0 | Debug the pipeline. Mechanism code and unit tests may be written before G1; no mechanism training or evaluation runs until G1 passes |
| G2 | Wed 23 Dec | Meta, Pyra, MoH all train end-to-end on last-4 without NaN; healing loss falls; unit tests pass; timing sweep table exists | Drop the failing mechanism to Tier B, run Tier A with the rest |
| Freeze | Wed 6 Jan | Tier A results + saved embeddings committed | Whatever isn't done is cut, not squeezed into exam weeks |
| Go/no-go | Wed 6 Jan (at Freeze) | Present on 22 Jan if: Tier A done with analysis tables generated · written-exam prep on track · presentations confirmed for 22 Jan. Commit by submitting the course form on 15 Jan | Present in March (P5) |

If the CV written moves from 22 Jan to the 18 Feb fallback, the freeze moves to 20 Jan.

## P0 — Setup and priors · Wed 25 – Sun 29 Nov

- [x] Repo structure, spec, FLOP priors (`scripts/flop_model.py`)
- [ ] Enter Project 1 in Amerini's winter scheduling form
- [ ] Find the March presentation date (form due 7 days before, repo frozen 2 days before)
- [ ] Ask a TA whether written and project each need 18/30 on their own
- [ ] Read, in the short blocks:
  - DreamSim §3–4 and Appendix A (training details)
  - Schiavella et al. 2025, methods + entropy analysis + Pareto section (Amerini's paper — know it best)
  - PoolFormer §3, PVT §3 (spatial-reduction attention), MoH §3

## P1 — Data and baseline · Mon 30 Nov – Wed 9 Dec

- [x] Locate `data.csv` for the chunked download (SPEC §6, O1): `scripts/fetch_data_csv.py`
- [x] Subsets in `data/splits/` (SPEC §6 Subsets)
- [x] Storage check: Colab VM 113 GB, institutional Drive 800 GB (SPEC §6)
- [ ] Measure the 224 px size and Drive → `/content` copy time on chunk 000 → full train or subset (O2)
- [x] Run the resumable prep job; verify 13,900 / 1,720 / 1,824 triplets (votes ≥ 6) and that every path exists
- [x] B0 zero-shot DINO (target 90.1): 90.1
- [x] B-rel: released DreamSim `dino_vitb16` scored with our eval code (target 94.6, O4): 94.8
- [x] B1 seed 1, record minutes per epoch on T4 (O3): 94.6, 5.8 min/epoch on T4
- [x] Timing harness on the baseline: T4 (fp16/fp32, batch 1/64) and X270 single core
- [x] Pin `requirements.txt` against the working Colab environment (partial: timm; peft and dreamsim after the next session)
- [x] **G1**: passed 9 Dec on a Colab T4

## P2 — Mechanisms and healing · Thu 10 – Wed 23 Dec

- [x] Meta, Pyra (R=2), MoH (2 shared + 4/10 routed), each with its CLS rule
- [x] Unit tests: Pyra with R=1 and identity W equals the original attention; MoH with all heads at weight 1 equals the original; Meta's CLS receives patch information; shapes at 224 and 448
- [x] Stage A healing; Stage B reuses the baseline training code
- [ ] Smoke run each mechanism on last-4 on the smoke subset (SPEC §6 Subsets)
- [ ] Tier C timing sweep at 224/448/672 px (no training needed)
- [ ] **G2**

## P3 — Experiments · Thu 24 Dec – Wed 6 Jan

- [ ] B1 seeds 2 and 3
- [ ] Tier A: M-L4, M-A12, P-L4, P-A12, H-L4, H-A12
- [ ] Save test embeddings + per-block features for every trained model (SPEC §8.3)
- [ ] Log every run in `results/runs.csv`
- [ ] Write the analysis scripts alongside the runs, tested on B1's outputs, then run on Tier A (laptop):
  - `stats.py`: bootstrap CIs, McNemar + Holm
  - `dispersion.py`: Gaussian and Kozachenko–Leonenko entropy, effective rank
  - Pareto plots: 2AFC vs T4 latency, vs CPU latency, vs FLOPs
- [ ] tier_a_plus: C1, M-L4-nh, M-F4
- [ ] **Freeze** and **go/no-go** for 22 Jan

## P4 — Exams · 7 Jan – 12 Feb

No project work. CV written 22 Jan, Robotics 1 written 12 Feb.

If go: slides and README finished, course form submitted 15 Jan, repo final 20 Jan,
present 22 Jan. P5's items then have to be done by 20 Jan.

## P5 — Analysis and delivery · 13 Feb – presentation

- [ ] Regenerate analysis tables and plots with the final runs (incl. any tier_a_plus)
- [ ] Hypotheses H1–H5: confirmed / refuted, one line each
- [ ] Notebook runs end-to-end on a fresh Colab with GPU (course requirement)
- [ ] README and slides, written by me
- [ ] Course form submitted 7 days before the presentation; repo final 2 days before
