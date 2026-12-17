# What lets the DiT memorize at d = 160: the removal-ladder result

Written 2026-12-17 from the result files in this folder. Every number below is in `pd3_runs/analysis/pd3_readouts.md` (ladder), `pd1_runs/analysis/pd1_readouts_cells.csv` (MLP phase diagram) or `pd2_runs/analysis/pd2_readouts.md` (DiT sweep). The pre-registration with the labels used here is `LADDER_PREREG.md`; the running log is `ICML_RESULTS.md`.

## The answer in one paragraph

The DiT escapes the d = 160 delay because of one thing: the feed-forward block inside each DiT block widens the 256-dim stream to 1024 and squeezes it back. That 1024-wide hidden layer gives the model enough capacity to memorize 500 training points even when they sit in a 5-dim signal inside 160 dims. Remove it (make the block 256 -> 256) and the DiT shows the full delay, the same as our MLP. Every other DiT ingredient was removed one at a time first (zero-init, adaLN time modulation, the 8-token split, the attention block) and none of them mattered. The things removed after it (time as a vector, the residual stream, LayerNorm, the linear read-in) did not matter either. So the DiT is not a counter-example to the d/h law; it is a model whose effective h is 4x its stream width.

## What we ran

A cumulative removal ladder from the DiT-lite of the PD2 sweep (S0) down to the paper's MLP (R8), at width 256, latent d in {8, 160}, seeds 42 and 43, the PD1/PD2 recipe (zeropad synthetic data, 5-dim signal, 500 points, 1M Adam steps, fp32). Each rung removes one more component and keeps everything removed before it:

| rung | removed at this rung | params (d 160) |
|---|---|---|
| S0 | nothing (DiT-lite, from PD2) | 4.96M |
| R1 | zero-init of the block outputs | 4.96M |
| R2 | adaLN time modulation (time added once to the stream instead) | 3.25M |
| R3a | the 8-token split (whole vector in one token, attention kept) | 3.32M |
| R3 | the attention block | 2.27M |
| R4 | the ratio-4 feed-forward block (ratio 1) | 0.43M |
| R5 | time as a vector (concatenated to the input instead) | 0.36M |
| R6 | the residual stream | 0.36M |
| R7 | LayerNorm | 0.36M |
| R8 | the linear read-in (= the paper's MLP, 4 hidden layers) | 0.30M |

36 runs, 0 diverged. The readout is the signal-subspace memorization index alpha at t = 0.1 (0 = the denoiser generalizes, about 0.8 = it reproduces training points) and mem_sig, the fraction of samples that copy a training point in the signal subspace. The full-space copy metric is not used because the sampler's noise floor in the 155 null coordinates hides copies at d = 160 (`ICML_RESULTS.md`, PD2 section).

The delay at a rung is G_r = alpha(d 8) - alpha(d 160). The reference is the PD1 MLP at width 256, G_0 = 0.693. Pre-registered labels: DELAY PRESENT if G_r >= 0.5 G_0 (0.347), ABSENT if G_r <= 0.2 G_0 (0.139), PARTIAL between.

## Results (seed means; SDs 0.00-0.04)

| rung | alpha(8) | alpha(160) | mem_sig(160) | G_r | G_r / G_0 | status | onset tau(8) | onset tau(160) |
|---|---|---|---|---|---|---|---|---|
| S0 (PD2 h 256 DiT, prelim.) | 0.806 | 0.736 | 0.310 | 0.070 | 0.10 | ABSENT | 50k | 150-250k |
| R1 | 0.835 | 0.772 | 0.362 | 0.063 | 0.09 | ABSENT | 50k | 200k |
| R2 | 0.830 | 0.709 | 0.261 | 0.121 | 0.17 | ABSENT | 50k | 300k |
| R3a | 0.842 | 0.569 | 0.142 | 0.274 | 0.39 | PARTIAL | 100k | 625k |
| R3 | 0.879 | 0.690 | 0.245 | 0.188 | 0.27 | PARTIAL | 75k | 525k |
| **R4** | 0.754 | **0.073** | **0.004** | **0.680** | **0.98** | **PRESENT** | 175k | never (1M) |
| R5 | 0.752 | 0.074 | 0.005 | 0.677 | 0.98 | PRESENT | 200k | never |
| R6 | 0.793 | 0.041 | 0.005 | 0.752 | 1.08 | PRESENT | 150k | never |
| R7 | 0.770 | 0.003 | 0.004 | 0.766 | 1.11 | PRESENT | 200k | never |
| R8 | 0.718 | -0.036 | 0.004 | 0.754 | 1.09 | PRESENT | 250k | never |
| L0 (PD1 MLP h 256, reference) | 0.654 | -0.039 | 0.004 | 0.693 | 1.00 | | 450k | never |

Labels by the letter of the pre-registration:
- T1 return rung: R4. The ratio-4 block is necessary for the escape, given everything removed before it.
- T2 attribution: SINGLE COMPONENT. The rise at R4 is +0.49 = 0.71 G_0; no other rung moves G by more than 0.15.
- T3 monotonicity: not monotone at one rung (R3 lowers G by 0.085 after R3a); every other step is flat or up.
- T4 onset: from R4 on, the d-160 model never crosses the memorization threshold in 1M steps in either seed. Before R4 it memorizes d 160 later than d 8 (4-7x later) but catches up.
- One flag: R7 (no LayerNorm) underfits at d 160 (corrected error per dim 2.6, above the 2.0 line we use for "broken model"), so its zero alpha(160) is partly a failed fit. R8 recovers and reproduces the PD1 reference almost exactly.

## What this means and what it does not

1. The delay is a capacity effect, relative to d. The MLP phase diagram (PD1, 90 runs) already showed alpha collapsing onto d/h (isotonic R2 0.989), with the MLP starting to memorize d 160 only at h 2048. The real-latent runs (RL2) showed the delay shrinking as width grows (onset ratio 3.9 -> 2.4 -> 1.5 for h 1024 / 2048 / 4096; h 256 never memorizes). The ladder adds: a DiT at stream width 256 behaves like an MLP of width about 1024 because its blocks are 1024 wide inside.
2. Yes, this implies a standard-width DiT memorizes d 160 within the same budget. A big latent on its own does not protect a DiT. The paper cannot say "use a large latent and the model will not memorize"; it can say the delay is set by d relative to effective capacity, and that we identified what sets that capacity in a DiT.
3. Direction of the MLP knob, to be precise: widening the hidden layer makes the MLP memorize more, not less. Narrowing it relative to d delays memorization, until the model is too small to fit the data at all (PD1's d/h >= 1.25 cells are broken fits, not protected models). It is a delay, not a prevention.
4. Open question, running now (ml6, pre-registered as the ladder's wave 2): is it the wide block specifically, or just parameter count? R3 -> R4 cuts the count 5x. Control A shrinks R3 to R4's count (width 108); control B widens R4 to R3's count (width 636). If the delay follows the count (A delays, B does not): the law reads as d over parameters across architectures, the cleanest outcome. If it follows the block (B delays, A does not): the law is stated for the MLP family with the DiT explained by its block width. PD1 leans toward the block reading, because the plain MLP at width 1024 (about 3M params) still delays. Expected about 6 h after the control gets a GPU.
5. Prediction being tested on ml7 (PD2's remaining cells, relaunched 2026-12-17 after the node's RAM-disk staging was wiped with 26 runs unfinished): a narrow DiT (h 64, so blocks 256 wide) should show the delay at d 160 like the MLP does, and h 128 (blocks 512 wide) should sit between. The 34 finished PD2 cells (h 512, most of h 256, h 128 at d 80/160) all memorize d 160: alpha(160) 0.70-0.77.

## Where things are

- `LADDER_PREREG.md`: design, order, labels, the parameter-matched control, and every deviation with its time.
- `pd3_runs/analysis/pd3_readouts.md` and `_cells.csv`: all per-run and per-cell numbers; `pd3_runs/analysis/*.csv`: the 36 per-run analysis tables; `pd3_runs/logs/`: training logs and the controller log.
- `scripts/synthetic_ladder.py`: the rung definitions (one class per preset); `scripts/pd3_controller.py`: the queue; `scripts/pd3_readouts.py`: the tables and labels above.
- `pd1_runs/analysis/`: the MLP phase diagram readouts; `pd2_runs/analysis/`: the DiT sweep so far; `PHASE_DIAGRAM_PREREG.md`, `PD2_PREREG.md`, `REAL_LATENT_PREREG.md`: their pre-registrations.
- `ICML_RESULTS.md`: the running log of all of the above, in order, with the numbers and the mistakes.
