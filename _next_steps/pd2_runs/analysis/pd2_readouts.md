# PD2 readouts (PD1 CSV: pd1_runs/analysis/pd1.csv; 17 PD2 per-run CSVs; final step 1000000; mem threshold 0.05; X1 tolerance 0.022)
Status: DiT cells complete 0/20; MLP h4096 runs with a final step 15/15; parameter counts known for 40 (arch,h,d) cells. DiT cells missing or partial: h64 d8, h64 d16, h64 d40, h64 d80, h64 d160, h128 d8, h128 d16, h128 d40, h128 d80, h128 d160, h256 d8, h256 d16, h256 d40, h256 d80, h256 d160, h512 d8, h512 d16, h512 d40, h512 d80, h512 d160.

## PD2 cell table (mean over seeds at the final step; tau_m = median first step with mem_sig >= thr, 'cN' = N censored seeds)
| arch | h | d | d/h | n_params | n | A (alpha) | A sd | M (mem_sig) | M sd | tau_m |
|---|---|---|---|---|---|---|---|---|---|---|
| dit | 512 | 160 | 0.3125 | 19751444 | 2 | 0.780 | 0.005 | 0.394 | 0.018 | 150k |
| mlp | 4096 | 8 | 0.0020 | 33894408 | 3 | 0.802 | 0.016 | 0.400 | 0.016 | 50k |
| mlp | 4096 | 16 | 0.0039 | 33959952 | 3 | 0.815 | 0.005 | 0.392 | 0.008 | 100k |
| mlp | 4096 | 40 | 0.0098 | 34156584 | 3 | 0.746 | 0.013 | 0.293 | 0.018 | 150k |
| mlp | 4096 | 80 | 0.0195 | 34484304 | 3 | 0.692 | 0.006 | 0.189 | 0.001 | 300k |
| mlp | 4096 | 160 | 0.0391 | 35139744 | 3 | 0.539 | 0.013 | 0.045 | 0.003 | >1000k c2 |

## D1 DiT collapse (isotonic R2 of the DiT cell means; PD1 thresholds) -- PROVISIONAL, 0/20 cells
- A = alpha at final: fewer than 6 cells
- M = mem_sig at final: fewer than 6 cells

## D2 DiT onset order (seeds with tau_m non-decreasing in d, of 3): h64: -, h128: -, h256: -, h512: - -> 0 pass / 0 fail -> **INCOMPLETE (provisional PARTIAL)**

## D3 DiT d-dependence (max - min of cell-mean A across d, per width): h64: - (0/5 d), h128: - (0/5 d), h256: - (0/5 d), h512: - (1/5 d) -> **INCOMPLETE**

## X1 h4096 continuation of the PD1 curve (per run; within = |obs - pred| <= 0.022)
PD1 isotonic curve, d/h -> A: 0.0039:0.797 0.0078:0.793 0.0156:0.733 0.0195:0.712 0.0312:0.667 0.0391:0.650 0.0625:0.559 0.0781:0.410 0.1250:0.207 0.1562:0.048 0.2500:0.027 0.3125:-0.028 0.6250:-0.038 1.2500:-0.150 2.5000:-0.150
| d | d/h | seed | predicted | observed | deviation | within |
|---|---|---|---|---|---|---|
| 8 | 0.0020 | 42 | 0.797 | 0.824 | 0.027 | NO |
| 8 | 0.0020 | 43 | 0.797 | 0.799 | 0.002 | yes |
| 8 | 0.0020 | 44 | 0.797 | 0.785 | -0.012 | yes |
| 16 | 0.0039 | 42 | 0.797 | 0.822 | 0.025 | NO |
| 16 | 0.0039 | 43 | 0.797 | 0.811 | 0.014 | yes |
| 16 | 0.0039 | 44 | 0.797 | 0.813 | 0.016 | yes |
| 40 | 0.0098 | 42 | 0.774 | 0.744 | -0.030 | NO |
| 40 | 0.0098 | 43 | 0.774 | 0.762 | -0.012 | yes |
| 40 | 0.0098 | 44 | 0.774 | 0.731 | -0.043 | NO |
| 80 | 0.0195 | 42 | 0.712 | 0.685 | -0.027 | NO |
| 80 | 0.0195 | 43 | 0.712 | 0.692 | -0.019 | yes |
| 80 | 0.0195 | 44 | 0.712 | 0.700 | -0.012 | yes |
| 160 | 0.0391 | 42 | 0.650 | 0.543 | -0.107 | NO |
| 160 | 0.0391 | 43 | 0.650 | 0.521 | -0.129 | NO |
| 160 | 0.0391 | 44 | 0.650 | 0.553 | -0.097 | NO |
- 7/15 observed runs within tolerance -> **BREAKS**

## X2 cross-architecture law (isotonic R2 of pooled MLP + DiT cell means) -- PROVISIONAL
- pooled vs log(d/n_params): R2 = 0.874 (decreasing) over 36 cells
- pooled vs log(d/h): R2 = 0.871 (decreasing) over 36 cells
  - context, mlp only vs log(d/n_params): R2 = 0.871 (decreasing) over 35 cells
  - context, mlp only vs log(d/h): R2 = 0.989 (decreasing) over 35 cells
  - context, dit only vs log(d/n_params): R2 = - (-) over 1 cells
  - context, dit only vs log(d/h): R2 = - (-) over 1 cells
- -> **INCOMPLETE**
