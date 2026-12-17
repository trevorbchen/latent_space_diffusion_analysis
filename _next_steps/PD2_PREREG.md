# PD2: DiT-lite width sweep and the MLP h 4096 wave (pre-registration, written 2026-12-14 22:54 PST, before any run started)

## Questions
1. Does the d/h law of PD1 hold for a transformer denoiser? PD1 found alpha_sig(1M) = F(d/h) for the paper's MLP (isotonic R2 0.999).
2. Does the PD1 collapse continue at h 4096 (d/h down to 0.002)?
3. Cross-architecture: with capacity measured as parameter count, do the MLP and DiT cells fall on one curve?

## Grid
- DiT-lite (synthetic_variants.make_dit_class: T = 8 tokens of d/8 channels, depth 4, 4 heads, adaLN-Zero; E16/E18/E19 construction), width h in {64, 128, 256, 512},
  d in {8, 16, 40, 80, 160}, seeds {42, 43, 44}, zeropad, 1M Adam steps lr 1e-4 batch 256, fp32, eval every 50k with 5000 samples. 60 runs. Node ml7.
- MLP h 4096 (PD1 recipe), d in {8, 16, 40, 80, 160}, seeds {42, 43, 44}. 15 runs. Node ml6 (polite queue: waits for a GPU nobody else is computing on).
- Readouts as PD1: A = alpha_sig at 1M, M = mem_sig at 1M, tau_m (mem_sig >= 0.05), per cell over 3 seeds.

## Pre-registered tests (letter first)
- D1 (DiT collapse): isotonic R2 of A over the 20 DiT cells vs log(d/h), log d, log h with PD1's thresholds -> CAPACITY COLLAPSE / PARTIAL / NO COLLAPSE.
- D2 (DiT onset order): PD1's T4 over the 4 widths; HOLDS AT EVERY WIDTH if >= 3 of 4 widths pass in all seeds; WIDTH-LIMITED if >= 2 fail; else PARTIAL.
- D3 (DiT d-dependence at all): if A varies by < 0.10 across d at every width (max - min of cell means), the DiT has NO D-DEPENDENCE in this range and D1 is reported as not applicable.
- X1 (h 4096 continuation): PD1's isotonic curve A = F(log(d/h)) (fit on the 30 PD1 cells) predicts the 15 new cells; CONTINUES if >= 12/15 observed means are within 2 pooled seed SDs (0.022) of the prediction (interpolated; cells below PD1's smallest d/h compare to the plateau value); BREAKS if <= 8/15; else PARTIAL.
- X2 (cross-architecture): pool MLP (PD1 + h 4096) and DiT cells with x = log(d / n_params) and separately x = log(d/h); isotonic R2 >= 0.90 for either -> SHARED LAW (name the x); else ARCHITECTURE-SPECIFIC.

## What each outcome would mean
- D1 CAPACITY COLLAPSE (+ X2 SHARED LAW): the paper's law is about denoiser capacity, not MLPs; the ICML framing stands.
- D1 NO COLLAPSE or D3 NO D-DEPENDENCE: the DiT does not see latent width as load; the paper scopes the law to MLP-class denoisers and reports the DiT as the boundary (R1b's small onset shift is then the real-data face of the same thing).
- X1 BREAKS: the collapse has a width limit; report it.

## Deviations
- 2026-12-15: the PD1 R2 quoted in question 1 (0.999) was from an isotonic fit that did not pool tied d/h cells; the tie-pooled value is 0.989 (PHASE_DIAGRAM_PREREG errata). X1's prediction curve and D1/X2 use the tie-pooled fit. Thresholds unchanged.
- 2026-12-15: X1 is reported as decided (BREAKS) with 12/15 runs observed, because the three pending d 8 runs cannot raise the within-tolerance count above 8/15; the final count will be recorded when they finish.
- Node assignment changed from the plan: the DiT sweep runs on ml7 (ml6 was fully loaded by other users at launch time) and the h 4096 wave on ml6; both behind the polite gate.
