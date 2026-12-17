# PD4: one-seed screen of the R3-to-R4 block change

Written December 17, 2026, before new PD4 training results. This is an exploratory causal screen, not a replication campaign. **Use seed 42 only.** The current user instruction supersedes the earlier plan to add screening seeds and a third confirmation seed.

## Question and scope

Which changes account for the reduction in copying from R3 to R4: the FFN expansion width, the trainable parameter budget, learning the second linear projection, or an interaction? Here "projection size" means the FFN expansion from stream width 256 to inner width 1024. It does not mean the input token embedding.

These are working hypotheses rather than mutually exclusive causes. Parameter count changes with expansion and projection learning; no disconnected or unused parameters will be added to manufacture a match. The existing parameter-matched controls constrain a simple count account, but also change stream width and cannot establish a universal parameter-count law on their own.

## Fixed protocol

- Reuse PD3 seed-42 R3 and R4 results as historical baselines.
- Zero-padded, rotated five-dimensional GMM; n = 500; latent d = 160 plus d = 8 as a functioning-model control.
- Depth 4; Adam 1e-4; batch 256; 1M steps; fp32; no changed optimizer, clipping, or time distribution.
- Evaluate every 50k, with 5000 generated samples. Read signal-projected copying, empirical-score alignment at t = 0.1, and held-out population-score errors.
- Use one GPU at a time under the existing idle gate. Stage a code snapshot and keep outputs separate from PD3. Retain checkpoints for diagnostic follow-up.

## First wave: ten runs, one seed each

R3 uses a trainable 256 -> 1024 -> 256 FFN with tanh-approximate GELU. R4 uses a 256 -> 256 Linear/GELU block with exact GELU. The new F0 control removes the activation-approximation difference before attributing effects to one of the main hypotheses.

| Case | Block or intervention | Total params at d=160 | Trainable params at d=160 | Role |
|---|---|---:|---:|---|
| R3@256, reuse | 256 -> 1024 -> 256, both projections trained | 2,267,296 | 2,267,296 | Copying reference |
| R4@256, reuse | 256 -> 256 -> GELU, no second projection | 428,192 | 428,192 | Low-copy reference |
| F0@256, new | R4 with the same GELU approximation as R3 | 428,192 | 428,192 | Activation control |
| F1@256, new | 256 -> 256 -> 256, both projections trained | 691,360 | 691,360 | Remove expansion while retaining output recombination |
| F2@256, new | R3, second projection frozen at its initial weights and bias | 2,267,296 | 1,217,696 | Test whether learning that projection is required |
| R3@108, new | Expanded two-projection model at R4@256's approximate parameter budget | 429,136 | 429,136 | Parameter-budget control A |
| R4@636, new | One-projection model at R3@256's approximate parameter budget | 2,271,952 | 2,271,952 | Parameter-budget control B |

Five new cases times two latent dimensions give ten new training runs. F2 has exactly R3's initial function under the same initialization seed; only the output-projection learning is disabled. Its total parameter count includes frozen weights and must not be presented as its trainable count.

The earlier two-seed parameter-control queue had no training processes or metrics when inspected. It and its chained seed-44 confirmation were replaced by this single-seed wave on December 17 at 09:40 PST (17:40 UTC). No training process was interrupted. The new controller is queued behind the one-GPU idle gate; no new training result is available at launch.

## Read results without forcing a three-way winner

- **F1 versus F0:** measures adding a learned output projection at narrow inner width, together with its additional active parameters. If copying returns, the second projection is a serious candidate.
- **R3 versus F1:** measures expansion with the two-projection topology held fixed, together with the associated increase in parameters.
- **R3 versus F2:** tests whether learning the expanded block's output projection is needed; the initial function and expanded topology match. Freezing also reduces the trainable budget, which remains a caveat.
- **F2 still copies:** learning the second projection is not necessary in that configuration. It does not prove that a second projection can be deleted, since a fixed rectangular map still maps the expanded features back to the stream.
- **Parameter controls A/B:** if lowering the budget suppresses copying while increasing it restores copying, with useful fits in both cases, that supports a budget account across these interventions. If A underfits, its low copying cannot support that conclusion.
- **Mixed outcomes:** report the interaction and use another targeted comparison. Do not force an exclusive width/parameters/projection label.

The historical PRESENT/ABSENT endpoint-gap labels are not a discontinuity or a temporal-delay test. Always report the complete copying/alpha curves and onset censoring alongside endpoint values.

## Quality and stopping criteria

For the d=160 exploratory endpoint, a candidate selective suppression has mem_sig <= 0.01, alpha <= 0.15, held-out signal population-score error <= 2.1, and corrected full-space error per coordinate C <= 0.1 at 1M. These pragmatic cutoffs are set before the new results; report all raw values, not only pass/fail labels. The R4 seed-42 reference has signal error approximately 1.026 and C approximately 0.008. A d=8 companion should reach at least 5% projected copying within the budget; otherwise label the model's training behavior unresolved rather than a selective high-dimension effect.

These criteria identify low copying over a finite horizon, not permanent nonmemorization or a privacy guarantee. Reject nonfinite/divergent models and report underfitting explicitly. An unexpected F0 result reopens the activation/optimization explanation before the main attribution proceeds.

## After the first wave

1. Transfer the smallest promising intervention to the **intact DiT-lite**. Keep attention, eight tokens, conditioning, and the original stream width. For an expansion intervention, retain both linear projections and the same GELU approximation.
2. Compare it with the intact baseline at matched protocol and population-score quality. An effect seen only in the attention-free R3 context is conditional on that context.
3. If the modified intact DiT still copies, hold the successful change fixed and test further components one at a time. Keep parameter-budget controls appropriate to the selected account; record interactions instead of assuming effects add.
4. Confirm the selected component by restoring it in the modified model and checking whether copying returns. Keep the quality readouts throughout.
5. Stop calling the result a DiT intervention if attention/token structure has been removed. Success means a useful intact-architecture denoiser with less copying over the measured horizon, rather than a model that cannot learn.

If output-projection learning is implicated, it is still actionable: freezing or constraining that map can be tested inside the intact model. No assumption is made that this branch must fail.

## Files

- [Model definitions](scripts/synthetic_ladder.py): new F0/F1/F2 presets; historical rung initialization and forward outputs are checked unchanged.
- [Controller](scripts/pd4_controller.py): default seed 42, separate persistent staging/output root, one-GPU gate, retained checkpoints.
- [Current readout snapshot](pd4_runs/PD4_RESULTS.md) and [bounded mirror](scripts/pd4_pull.py): copying/quality tables and local synchronization until the wave finishes.
- [Project context](LADDER_FINDINGS.md): measured findings and mechanistic limitations.
- [Original preregistration](LADDER_PREREG.md): historical screening labels; this document records the new one-seed instruction without rewriting that history.
