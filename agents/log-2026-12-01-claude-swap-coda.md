# 2026-12-01: swap-trained coda lens, trained on NDIF (branch `idea/swap-coda`)

Plan: `~/.claude/plans/pasted-content-id-efce-here-n-wise-cosmos-of-404b6ebd-c7ac-494c-8f5a-5767e1da9642.md` (approved by the user).

- **Why:** NDIF now runs backward passes for every account (120 min of runtime per hour). That removes the blocker in `run-on-lens.md` §4.1. The user chose the swap-trained coda lens (it reads the state; mingly's swap test: donor 0.92–1.00), with no v9 safety submission first. Top 50 needs about 0.72 (11-30).
- **The lens:**
  - at a coda visit v (42–47, layer v−24), edit the state entering the visit at the question's last `?`: `x + (x·A)·B + b`, rank 32, B starts at 0;
  - run layers v−24..23 and the final head, and read the logits there;
  - half the training rows take the previous prompt's state and target (swap training).
- **NDIF facts learned:**
  - a backward pass through the coda works remotely;
  - **every job is cut off at 600 s** (`RemoteError: Your job exceeded the execution timeout of 600.0s`);
  - a step at batch 16 takes 9–14 s, slower at earlier visits and when two jobs run at once;
  - sessions are now 30 steps (about 4–7 min).
- **Pilot** (`research/ndif_coda_train.py --pilot`, 1407008): loss 19 → 4 in 20 steps at visit 44, batch 8, 4.2 s/step.
- **Training running:** chain A 44 → 42, chain B 46 → 43 → 45; 800 steps each, 600 for 45. Weights in `research/data/coda_swap-v{v}.safetensors`, logs in `research/data/coda_train-{A,B}.log` and `coda_swap_train.jsonl`.
- **Eval check** (`research/ndif_coda_eval.py`, `research/coda_report.py`, d30581c): 20 held-out questions at visit 46 after 80 steps. The pipeline works, and the **swap audit gives donor 0.80, host 0.00.**
- **Open:**
  - full evaluation of 44 and 46 when they finish (about 23:00 CST);
  - the gate: held-out ≥ 0.69, dev not below v8, donor ≥ 0.8;
  - then the entry. `DATASET_BUDGET` must drop from 13 to 10 min.
  - Phase 1 closes 12-04 23:59 AoE.
