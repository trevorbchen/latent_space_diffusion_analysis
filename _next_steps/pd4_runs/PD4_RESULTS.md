# PD4 one-seed FFN causal screen

Seed 42 only. New runs analyzed to 1M: 0/10. R3/R4 at width 256 are historical baselines.

No exclusive width/parameter/projection attribution is assigned automatically.

| case | d | last step | alpha | copying | signal error | C | first copying >=5% | endpoint reading |
|---|---:|---:|---:|---:|---:|---:|---|---|
| R3@256 | 8 | 1000000 | 0.874 | 0.4338 | 15.596 | 1.9663 | 50000 | companion crosses |
| R3@256 | 160 | 1000000 | 0.701 | 0.2398 | 11.660 | 0.0753 | 500000 | quality gate fails |
| R4@256 | 8 | 1000000 | 0.748 | 0.2794 | 12.434 | 1.5273 | 200000 | companion crosses |
| R4@256 | 160 | 1000000 | 0.069 | 0.0036 | 1.026 | 0.0076 | >1000000 (censored) | selective low-copy candidate |
| F0@256 | 8 | pending | | | | | | |
| F0@256 | 160 | pending | | | | | | |
| F1@256 | 8 | pending | | | | | | |
| F1@256 | 160 | pending | | | | | | |
| F2@256 | 8 | pending | | | | | | |
| F2@256 | 160 | pending | | | | | | |
| R3@108 | 8 | pending | | | | | | |
| R3@108 | 160 | pending | | | | | | |
| R4@636 | 8 | pending | | | | | | |
| R4@636 | 160 | pending | | | | | | |

The endpoint gates are exploratory and predeclared in FFN_CAUSAL_SCREEN.md. No crossing by 1M is a censored observation, not permanent nonmemorization.

F0 matches R3's GELU approximation in the one-projection block. F1 retains two trainable projections at inner width 256. F2 freezes R3's output projection and preserves its initial function; total and trainable parameter counts differ.

Inspect all curves and the parameter-matched controls before choosing the next intervention. Transfer any candidate to the intact DiT before claiming a DiT result.
