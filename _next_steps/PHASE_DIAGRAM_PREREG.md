# Phase diagram PD1: hidden width x latent width (pre-registration, written before any run finished)

Written 2026-12-01 12:38 PST. Target: ICML 2027 (abstract Jan 14, paper Jan 22, 2027, AoE). Launched 2026-12-01 12:38 PST on ml6 (user rshahbab), GPUs 0 and 1 only.

## Question
The ICLR revision ends with a capacity reading: in the fixed-width MLP denoiser the delay of memorization with excess latent width d
shrinks as the hidden width h grows (E13-full: endpoint gap G 0.565 at h256 -> 0.112 at h768 -> 0.088 at h2048, two d values, two seeds).
PD1 asks whether the delay is a function of the load per unit d/h, across a grid wide enough to separate "d/h" from "d alone" and "h alone".

## Grid (wave 1, 90 runs; manifest in _next_steps/pd1_runs/runs/manifest.json)
- construction: zeropad (d_intrinsic 5, k 10 modes, n 500, scale 3, sigma_signal 1), as in E8/E13-full
- hidden h in {64, 128, 256, 512, 1024, 2048}; latent d in {8, 16, 40, 80, 160}; seeds {42, 43, 44}
- 1M Adam steps, lr 1e-4, batch 256, fp32 (no TF32), eval every 50k with 5000 generated samples; the paper's MLPScore (3 hidden layers, GELU, 32 Fourier time frequencies)
- wave 2 (not launched): h 4096 at the same d and seeds, if wave 1 motivates it
- code: experiment_v2.py (md5 b79f24af...), synthetic_variants.py (a8efce10...), synthetic_variant_run.py (79580c70...) staged at ml6:/dev/shm/rshahbab_lsd/code (matplotlib stub, never called); controller _next_steps/scripts/pd1_controller.py; puller _next_steps/scripts/pd1_pull.sh

## Readouts (same definitions as the rebuttal analyses, synthetic_variant_analyze.py, t = 0.1, signal subspace)
- A(h,d): alpha_sig at 1M steps, mean over seeds (empirical-score alignment; the quantity behind E13-full's G)
- M(h,d): mem_sig at 1M steps (NN-ratio < 1/3 after projection onto the signal subspace), mean over seeds
- tau_m(h,d): first evaluation step with mem_sig >= 0.05, per seed, censored at 1M; cell value = median over seeds
- delay at fixed h: D(h) = tau_m(h, 160) / tau_m(h, 8) (censored cells reported as "> ratio" and excluded from the collapse fit)
- endpoint gap at fixed h: G(h) = A(h, 8) - A(h, 160) (generalizes E13-full's G from d 40 to d 160)

## Pre-registered tests and labels (reported by the letter first)
T1 collapse. Pool the 30 cells. Fit A against x = log(d/h) with isotonic (monotone) regression; record R2_ratio. Repeat with x = log d (R2_d) and x = log h (R2_h).
   CAPACITY COLLAPSE if R2_ratio >= 0.90 and R2_ratio - max(R2_d, R2_h) >= 0.10; NO COLLAPSE if R2_ratio < 0.70 or R2_ratio <= max(R2_d, R2_h); PARTIAL otherwise.
   Same fit on M; a disagreement between the A-label and the M-label is reported as such, not resolved.
T2 equal-load check. For cell pairs whose d/h differ by at most a factor 1.25 (e.g. (d8,h256) vs (d16,h512) vs (d40,h1280 absent) ...), |A difference| <= pooled seed SD in at least 80% of pairs -> PASSES; otherwise FAILS.
T3 delay shrinks with width. D(h) and G(h) both non-increasing in h over the uncensored range -> SHRINKS; either increases by more than one seed SD at any step -> DOES NOT SHRINK; otherwise MIXED.
T4 onset order. Within each h, tau_m non-decreasing in d (the ICLR claim) in all three seeds at >= 5 of 6 widths -> DELAY HOLDS AT EVERY WIDTH; fails at >= 2 widths -> DELAY IS WIDTH-LIMITED; otherwise PARTIAL.

## What each outcome would mean for the ICML paper
- CAPACITY COLLAPSE + SHRINKS: the paper's claim becomes "excess latent width delays memorization in proportion to the load per hidden unit"; the phase diagram is Figure 1.
- PARTIAL or NO COLLAPSE with SHRINKS: width matters but d/h is not the sufficient statistic; report the two-variable map and do not claim a single-parameter law.
- DOES NOT SHRINK: E13-full was a two-point artifact; the capacity reading is withdrawn.

## Deviations
(none yet)

## Deviations and errata (2026-12-03 15:46 PST, written after the analysis)
- Results: `_next_steps/ICML_RESULTS.md`; readouts `_next_steps/pd1_runs/analysis/pd1_readouts.md`. Labels by the letter: T1 CAPACITY COLLAPSE (A and M), T2 FAILS, T3 DOES NOT SHRINK, T4 DELAY HOLDS AT EVERY WIDTH.
- Erratum in the interpretive mapping: "DOES NOT SHRINK -> the capacity reading is withdrawn" assumed G(h) = A(h,8) - A(h,160) is monotone in h. Under a d/h collapse it is peaked (small when both d sit on the same plateau, largest when the transition lies between them), so T3 as written cannot distinguish the hypotheses on this width range. The letter label stands; the mapping sentence is withdrawn as a pre-registration error, not as a result.
- T3's D(h) is undetermined at every h because d = 160 never reaches mem_sig 0.05 within 1M steps at any width; the pre-registration did not anticipate full censoring of d_max.
- T4 is vacuous at h 64 and 128 (every cell censored at 1M; ties count as non-decreasing).
- Erratum (2026-12-15): the isotonic fit in `pd1_readouts.py` did not pool cells with identical d/h before PAVA, so the T1 R2 depended on the input order of tied cells (0.999 as first reported). With ties pooled (weighted PAVA) the T1 values are 0.989 (alpha) and 0.992 (mem_sig); single-variable R2 unchanged; labels unchanged.
- The analyzer ran on the node (CPU) from the checkpoints in /dev/shm; intermediate checkpoints (50k-950k) were deleted after the CSV was pulled, the 1M checkpoints, generated samples, data and metrics were kept.
