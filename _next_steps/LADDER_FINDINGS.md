# Latent dimension, denoiser capacity, and memorization: project context

**Snapshot: December 17, 2026.** This is a standalone handoff for collaborators reading the ladder-findings branch. It covers the original project, December experiments, interpretation limits, and remaining tests. Results come from the linked repository files. Mechanistic interpretations and ICML assessments are distinguished from measured findings.

## Current conclusion

Latent dimension and denoiser architecture strongly affect training-set copying within the tested budgets. The removal ladder identifies a consequential feed-forward **block replacement**: at latent dimension 160, copying falls from 24.5% to 0.4%, while held-out signal population-score error falls from 11.73 to 1.07.

The mechanism remains open. This replacement changes hidden expansion, the number of linear projections, parameter count, and parameterization together. Attention and other DiT components have already been removed. The evidence does not yet establish that internal expansion alone explains the DiT's behavior, that its effective width is four times its stream width, or that an intact DiT can be made nonmemorizing without a quality cost.

This supersedes the earlier summary in this file that attributed the escape to "one thing" and equated a width-256 DiT with a width-1024 plain MLP. The numerical findings are retained; those stronger interpretations are withdrawn.

## 1. Original project and experimental setting

The original question was: **does increasing a diffusion model's latent dimension, while preserving the underlying signal, delay copying relative to population learning?** The current question also asks how that effect depends on denoiser architecture and capacity.

| Quantity | Meaning |
|---|---|
| d | Ambient latent dimension: number of scalar coordinates diffused in the vector experiments. |
| D | Known synthetic signal-subspace dimension, usually 5. |
| h | Plain MLP hidden-layer width, or DiT residual-stream width. These are different architectural quantities. |
| m | Feed-forward inner width; the original DiT-like block uses m = 4h. |
| n | Diffusion training examples: usually 500 synthetic points or 1000 image latents. |
| Training time | Optimization steps, distinct from diffusion time t. |

The synthetic signal is a ten-component GMM in five dimensions, with center norm 3 and within-component signal standard deviation 1. Data are randomly rotated, so the model does not receive privileged signal coordinates. Earlier experiments add independent noise in the extra coordinates. PD1-PD3 instead **zero-pad** before rotation: extra clean coordinates are exactly zero, but forward diffusion adds noise to them and the network must learn to denoise them.

PD1-PD3 use OU noising,

    x_t = exp(-t) x_0 + sqrt(1 - exp(-2t)) epsilon,

times uniform on [0.01, 3], Adam learning rate 1e-4, batch size 256, fp32, and 1M training steps. Evaluations every 50k steps generate 5000 samples. The reference MLP has three GELU hidden layers and concatenated Fourier time features. DiT-lite has eight vector tokens, four blocks, four attention heads, adaLN-Zero conditioning, and feed-forward expansion ratio 4. It is a small vector-latent denoiser; extrapolation to production text-conditioned image DiTs is untested.

Sources: [PD1 protocol](PHASE_DIAGRAM_PREREG.md), [PD2 protocol](PD2_PREREG.md), [ladder protocol](LADDER_PREREG.md), [DiT/variant definitions](scripts/synthetic_variants.py), [ladder code](scripts/synthetic_ladder.py).

## 2. Metrics: copying, score alignment, error, and onset

### Copying tests and the null-noise floor

A generated point is counted as a near-copy if its distance to the nearest training point divided by its distance to the second-nearest training point is below 1/3.

- **mem_full:** use all generated coordinates.
- **mem_sig:** unrotate generated and training vectors and apply the same test in the known D-dimensional signal subspace.
- **Image copying:** apply the ratio test in pixel space after decoding.

Signal projection is essential. Reverse sampling stops at positive diffusion time t_min = 0.01. The measured generated null-coordinate RMS is about 0.165. At d = 160, noise in 155 null coordinates adds about 2.05 to distance from every training point. Full-space copying can therefore read zero even when the signal content is copied heavily. This is detector blindness, and is why PD1-PD3 use the projected readouts.

Earlier five-seed, 5M-step controls already separated the two effects: from d = 5 to 40, full-space copying falls from approximately 29.9% to 0.1%, while signal-projected copying falls from 29.9% to about 1.2%, against roughly 0.4% chance copying from fresh population draws. A real decline remains, but the full-space detector exaggerates it. Detection of constructed signal copies stays around 57-58% across dimensions under the terminal-noise convention, so even the projected test is imperfect.

Sources: [E2 findings](E2_RESULTS.md), [copy-test data](e2_results.csv), [null-energy probe](pd2_runs/analysis/null_energy_probe_2026-12-16.txt).

### Alignment is not a copying percentage

Let s_theta be the learned score, s_pop the analytic population score, and s_emp the empirical score of the finite training set. In the signal subspace, at t = 0.1,

    alpha = <s_theta - s_pop, s_emp - s_pop> / ||s_emp - s_pop||^2.

Inner products average over held-out noisy population samples. The population score has alpha = 0 and the exact empirical score has alpha = 1. Alpha is a projection coefficient, not a copying probability. Zero alpha alone does not prove a good population fit; large orthogonal errors can remain.

**err_sig** separately measures held-out squared population-score error summed over the signal coordinates, without dividing by D. **C** in the ladder tables is full-space population-score error per coordinate estimated from logged denoising losses. These measurements should not be interchanged as d varies. [Analyzer definitions](scripts/synthetic_variant_analyze.py)

### Endpoint gap and temporal delay are different readouts

The ladder's gap is G_r = alpha_r(8) - alpha_r(160) at 1M steps. With reference MLP gap G_0 = 0.693, its preregistered labels are PRESENT when G_r >= 0.5 G_0, ABSENT when G_r <= 0.2 G_0, and PARTIAL between.

These are thresholds on an **endpoint alignment gap**. They are not physical phases and do not determine whether a temporal delay exists. The separate onset tau is the first evaluation with mem_sig >= 0.05. No crossing by 1M means right-censoring, not proof that the model will never memorize.

For example, R1 is labeled ABSENT while its onset is 200k at d = 160 and 50k at d = 8: a fourfold temporal delay still exists. Report endpoint and onset results together.

## 3. How the mechanism account evolved

### Frozen-feature model

The original theoretical work extends Bonnaire et al.'s RFNN setting to anisotropic data and examines spectral groups conditionally associated with signal, extra coordinates, samples, and a tail.

An early "buffer" narrative incorrectly suggested that intermediate modes form a queue. Frozen-feature readout modes learn **in parallel** at rates set by eigenvalues. Adding modes alone does not force sample modes to wait.

A later RFNN account studies how normalization and input variance entering tanh change signal and nonlinear-residual spectral scales. A fixed-operating-point control removes most of the spectral ratio's endpoint growth: 1.09x versus 3.17x over d = 40 to 240. This supports an operating-point contribution inside the RFNN. Finite-mixture spectral separation and eigenvector alignment need additional conditions, and the sample-edge decomposition uses a measured coefficient. It does not independently derive near-copying onset.

### Trained MLP controls

The RFNN account does not directly transfer: input-gain interventions in the trained MLP do not recover the predicted timing change. Zero padding and redundant signal coordinates also delay copying, so added clean nuisance noise is unnecessary. Extra noisy inputs alone and extra unpredictable outputs alone do not reproduce the delay. Supplying exact scores for the null coordinates through a fixed bypass largely restores narrow-latent copying and alignment.

These interventions motivate a **denoising-load/interference hypothesis**: the extra denoising task changes how a shared network learns training-specific structure. They have not identified the representation or optimization mechanism, or explained the MLP-DiT difference.

One historical label needs reconciliation before reuse: bypass alpha 0.690 and copying 19.8% exceed the narrow-baseline ranges ending at 0.685 and 17.2%. This supports restored substantial copying, but fails a literal "within the baseline spread" requirement.

Sources and chronology: [architecture/control program](DIT_PLAN.md), [results log](ICML_RESULTS.md). Historical logs retain some earlier interpretations; this synthesis records the narrower current reading.

## 4. PD1: width matters for the plain MLP

PD1 contains 90 runs: six hidden widths {64, 128, 256, 512, 1024, 2048}, five latent dimensions {8, 16, 40, 80, 160}, three seeds per cell.

Selected 1M-step means:

| MLP h | mem_sig at d = 40 | alpha at d = 160 | mem_sig at d = 160 |
|---|---:|---:|---:|
| 256 | 0.0053 | -0.0391 | 0.0039 |
| 512 | 0.0331 | -0.0354 | 0.0031 |
| 1024 | 0.1423 | -0.0051 | 0.0037 |
| 2048 | 0.2341 | 0.2780 | 0.0083 |

At d = 40, widening increases copying from 0.5% to 14.2% to 23.4% over h = 256 -> 1024 -> 2048. Thus "width does not matter for the MLP" is incorrect. At d = 160, even h = 2048 never reaches 5% copying by 1M in any seed. A gap between two dimensions can grow or shrink as both cells move along different parts of their learning curves.

Within PD1, a tie-pooled isotonic fit against log(d/h) has in-sample R^2 = 0.989 for alpha and 0.992 for copying, stronger than either variable alone. The initial 0.999/0.995 values were inflated because equal input values were not pooled before isotonic regression; the code and recorded values have been corrected.

This is an approximate organizing relationship. The preregistered equal-load test fails: only 9/40 pairs within a factor 1.25 in d/h fall within the pooled seed SD. Exactly equal ratios can also differ substantially: (d=40,h=512) and (d=160,h=2048) both have d/h = 0.078125, but alpha is 0.515 versus 0.278, a difference of 0.237. Earlier log wording capping exact-ratio differences at 0.083 is incomplete.

The post-hoc generalization analysis suggests low population-score error at intermediate load, memorization at low load, and underfitting at high load. This interpretation was not preregistered. Low copying from an underfit network is not evidence of useful memorization control.

Sources: [cells](pd1_runs/analysis/pd1_readouts_cells.csv), [readouts](pd1_runs/analysis/pd1_readouts.md), [generalization analysis](pd1_runs/analysis/pd1_generalization.md), [protocol/errata](PHASE_DIAGRAM_PREREG.md).

## 5. Image experiments: R1 and RL2

The image studies use vector encoder means from VAEs trained separately at each latent dimension, with a diverse diffusion subset of 1000 images. The main score MLP has depth five and width 1024, trained with SGD and momentum. An Adam control also shows a dimension-dependent delay. These settings differ from PD1-PD3.

An autoencoder that erases sample identity limits detectable copying. The operational reconstruction-identity thresholds are approximately d = 70 on CelebA and 140 on CIFAR-10. They are properties of the VAE and copying test, not estimates of intrinsic dimension. Above them, the original CelebA onset slowdown is about 3.6x; CIFAR-10 evidence is weaker and less monotone.

At the widest CelebA latents, reported FID worsens as copying declines. FID uses the training subset as reference and can reward copies. An independent-reference, matched-quality benefit remains unestablished.

R1 retrains the CelebA VAEs and compares parameter-comparable MLP and vector DiT-lite denoisers. The MLP delay replicates; DiT-lite copies nearly the whole subset by 2M at each tested dimension. Fine-grid onset ratios for d = 200 versus 80 are approximately 3.87 for MLP-SGD, 6.35 for MLP-Adam, and 1.49 for DiT-lite. "No DiT delay" is therefore too absolute.

RL2 increases the real-latent MLP hidden width:

| h | Time to 5% copying at d = 80 | Time to 5% at d = 200 | Ratio |
|---|---:|---:|---:|
| 256 | Not reached by 2M | Not reached by 2M | Undefined |
| 1024 | 0.30M | 1.16M | 3.87 |
| 2048 | 0.15M | 0.36M | 2.40 |
| 4096 | 0.10M | 0.15M | 1.50 |

Onset means use five finite seeds, including specified replacements. The 50k evaluation interval limits precision for the fastest crossings. At h = 4096, d = 200, four finite runs end at 1.7M and only one reaches 2M. Its 2M copying level is not a complete five-seed mean or a demonstrated asymptotic plateau.

Reproducibility correction: Amendment 3 of [REAL_LATENT_PREREG.md](REAL_LATENT_PREREG.md) records that the capacity-loss VAE recipe failed the identity check. Successful R1 VAEs use the final launch-script recipe, including beta 0.05 and the modern reconstruction objective. Older manuscript VAE methods describing the capacity-loss recipe need reconciliation.

Sources: [protocols/amendments](REAL_LATENT_PREREG.md), [results](ICML_RESULTS.md), [RL2 metrics](rl2_runs/).

## 6. PD2: limits of the d/h relationship and partial DiT results

The MLP h = 4096 extension is complete, with 15 runs. At d = 160, alpha averages 0.539 and copying averages 4.5% at 1M; two of three seeds do not cross 5%. The PD1 curve predicts alpha about 0.650. Only 7/15 new runs lie within the preregistered tolerance 0.022: X1 is **BREAKS**. This contradicts a precise universal d/h law. Failure to catch up within the horizon also does not establish that longer training could never align trajectories.

The latest mirrored DiT CSVs contain 34/60 intended runs. Completed three-seed d = 160 cells are:

| DiT stream h | FFN inner m | Alpha at 1M | mem_sig |
|---|---:|---:|---:|
| 128 | 512 | 0.704 | 0.262 |
| 256 | 1024 | 0.736 | 0.310 |
| 512 | 2048 | 0.769 | 0.387 |

The h = 256, d = 8 anchor has only one completed seed in this snapshot, so S0's gap remains preliminary. The aggregate [PD2 readout](pd2_runs/analysis/pd2_readouts.md) predates some per-run files; the table above uses [mirrored DiT CSVs](pd2_runs/analysis/ml7/). The 26 missing runs were last recorded as relaunched on December 17. These statements describe mirrored data, not a fresh inspection of remote processes.

The cross-architecture mismatch is central: at d = 160, a plain MLP with every hidden layer width 1024 has alpha about -0.005 and 0.4% copying, while DiT stream width 256 with inner width 1024 has alpha 0.736 and 31.0% copying. **Maximum layer width alone does not explain the difference.** Parameter count has not been established as a sufficient variable either.

Sources: [PD2 protocol](PD2_PREREG.md), [MLP extension CSVs](pd2_runs/analysis/ml6/), [DiT CSVs](pd2_runs/analysis/ml7/), [chronology](ICML_RESULTS.md).

## 7. PD3: cumulative removal ladder

Each rung retains all earlier removals. All use h = 256, d in {8,160}, two screening seeds, and 1M steps. S0 is PD2 DiT-lite. L0 is the three-hidden-layer PD1 MLP; R8 has four hidden layers and is not an identical L0 rerun.

| Rung | Additional change | Model after the change | Parameters at d = 160 |
|---|---|---|---:|
| S0 | None | Eight-token DiT-lite, adaLN-Zero, attention, expanded FFNs | 4.96M |
| R1 | Remove zero initialization | Default-initialized modulation/head | 4.96M |
| R2 | Remove adaLN | Time added to stream, pre-LN transformer | 3.25M |
| R3a | Replace eight tokens with one | Whole vector in one token, attention retained | 3.32M |
| R3 | Remove attention | One-token pre-LN residual MLP, expanded FFNs | 2.27M |
| R4 | Replace expanded FFNs | Single-linear/GELU residual blocks | 0.43M |
| R5 | Concatenate time features at input | Linear read-in, pre-LN residual blocks | 0.36M |
| R6 | Remove residual connections | Normalized feed-forward blocks | 0.36M |
| R7 | Remove LayerNorm | Plain blocks with linear read-in | 0.36M |
| R8 | Remove linear read-in structure | Four-hidden-layer plain MLP | 0.30M |

### Endpoint and onset results

Fractions use unit scale: 0.245 means 24.5%. S0 is preliminary; other PD3 rows use two seeds. Censored means no 5% crossing by 1M.

| Rung | alpha(8) | alpha(160) | mem_sig(160) | Gap G_r | Original gap label | Onset at d=8 | Onset at d=160 |
|---|---:|---:|---:|---:|---|---:|---:|
| S0 | 0.806 | 0.736 | 0.310 | 0.070 | ABSENT | 50k | 150-250k |
| R1 | 0.835 | 0.772 | 0.362 | 0.063 | ABSENT | 50k | 200k |
| R2 | 0.830 | 0.709 | 0.261 | 0.121 | ABSENT | 50k | 300k |
| R3a | 0.842 | 0.569 | 0.142 | 0.274 | PARTIAL | 100k | 625k |
| R3 | 0.879 | 0.690 | 0.245 | 0.188 | PARTIAL | 75k | 525k |
| R4 | 0.754 | 0.073 | 0.004 | 0.680 | PRESENT | 175k | Censored |
| R5 | 0.752 | 0.074 | 0.005 | 0.677 | PRESENT | 200k | Censored |
| R6 | 0.793 | 0.041 | 0.005 | 0.752 | PRESENT | 150k | Censored |
| R7 | 0.770 | 0.003 | 0.004 | 0.766 | PRESENT | 200k | Censored |
| R8 | 0.718 | -0.036 | 0.004 | 0.754 | PRESENT | 250k | Censored |
| L0 | 0.654 | -0.039 | 0.004 | 0.693 | Reference | 450k | Censored |

No recorded divergence occurred among 36 completed ladder runs. R7 nonetheless has C = 2.61 at d = 160, above the control's underfit threshold 2.0. Its low alpha cannot be read as successful learning on all coordinates. R8 has C = 0.76 and a similar low-copy endpoint.

### The consequential block replacement

At d = 160, R3 -> R4 gives:

| Readout at 1M | R3 | R4 |
|---|---:|---:|
| Signal-copying fraction | 0.245 | 0.004 |
| Empirical-score alignment | 0.690 | 0.073 |
| Held-out signal population-score error | 11.727 | 1.070 |
| Parameters | 2,267,296 | 428,192 |

Reduced copying accompanies better population-score fit in the signal subspace. This makes the result more informative than low copying from uniformly poor fitting. It remains a two-seed, finite-horizon synthetic result.

The [implementation](scripts/synthetic_ladder.py) changes each residual block, with z = LN(h), as follows:

    R3: h <- h + W2 GELU(W1 z)     widths 256 -> 1024 -> 256
    R4: h <- h + GELU(W z)         widths 256 -> 256

R4 removes the second linear projection and changes the GELU approximation setting. It is not the width-only replacement 256 -> 256 -> 256. Removing W2 also changes how nonlinear features can be recombined into signed residual updates. That is another possible mechanism to test, not a demonstrated explanation.

### Preserve the preregistered labels with their scope

- **T1: first return at R4.** Conditional on the earlier removals. It does not establish necessity in the intact DiT or every removal order.
- **T2: SINGLE COMPONENT by the written threshold.** R4 increases the endpoint gap by 0.492, about 0.71 G_0. The named intervention bundles multiple architectural changes.
- **T3: NOT MONOTONE.** Removing one-token attention at R3 lowers the gap by 0.085 and raises alpha(160) from 0.569 to 0.690. Earlier components can matter quantitatively without crossing a label threshold.
- **T4: onset return at R1.** Endpoint and timing labels disagree. Before R4, d = 160 memorizes four to seven times later but has substantial copying by 1M. From R4 onward, its 5% onset is censored.

Sources: [full readout](pd3_runs/analysis/pd3_readouts.md), [cells](pd3_runs/analysis/pd3_readouts_cells.csv), [checkpoint data](pd3_runs/analysis/pd3_all.csv), [preregistration](LADDER_PREREG.md), [code](scripts/synthetic_ladder.py).

## 8. Open mechanistic questions

### How does width affect the MLP and DiT families?

Width demonstrably matters within the MLP family. A plausible account is that population-score learning and fitting individual training examples have different representation/optimization demands, and the extra denoising task changes their competition. The exact-null-score bypass supports a role for that task.

However, merely saying "capacity" leaves the architecture difference unexplained. Equal widest layers do not produce equal outcomes, and precise d/h extrapolation fails. A useful mechanism should predict changes across block shape, width, and training duration in both families.

### What does the block intervention establish causally?

A mechanistic explanation remains open. Replacing the whole block has a large effect under the tested recipe. Attribution to expansion width alone is confounded by the removed projection, parameter count, parameterization/optimization effects, and earlier removals. A cumulative ladder measures conditional effects along one path; it does not rule out interactions or prove all earlier components irrelevant.

### Is there evidence for a discrete transition?

No discontinuity has been demonstrated. The decisive comparison samples expansion ratio 4 against a structurally different ratio-1 block. Ratios 2 and 3 in an otherwise fixed intact DiT have not been measured. A smooth response could produce the endpoint contrast. PRESENT/ABSENT are imposed thresholds on continuous quantities. A mechanism need not be discontinuous; it should predict the measured response.

### Does the result support practical memorization control in an intact DiT?

DiT-lite already memorizes in this small-data setting. The ladder motivates testing whether a targeted block change delays copying while retaining useful generation. That practical conclusion is open for the intact architecture, real-image quality under matched conditions, longer training, and larger datasets. Large latent dimension alone is not a validated privacy guarantee.

## 9. Pending work and proposed discriminating experiments

### Current one-seed causal screen

The next screen uses **seed 42 only**, per the current instruction. [FFN_CAUSAL_SCREEN.md](FFN_CAUSAL_SCREEN.md) specifies the ten-run first wave: a GELU-matched one-projection control, a narrow two-projection block, a wide block with its output projection frozen, and the two parameter-matched controls, each at d = 8 and 160. The historical R3/R4 seed-42 runs are reused. The pending multi-seed control queue and its chained third seed were replaced without interrupting training on December 17 at 09:40 PST. The screen tests candidate causes and permits interactions rather than forcing a three-way winner.

Population-score quality is a required readout. A successful intervention will next be tested inside the intact DiT, with further ablations performed while holding any successful change fixed. The present queue does not establish permanent nonmemorization or an intact-DiT result.

### Earlier parameter-control plan, superseded by the one-seed screen

The [ladder protocol](LADDER_PREREG.md) records parameter-matched controls at R3 -> R4:

- **A, SHRINK:** R3 at width 108, approximately R4@256's parameter count. At d = 160 its d/h is about 1.5, making underfitting a known risk.
- **B, WIDEN:** R4 at width 636, approximately R3@256's parameter count.
- The original plan used two seeds per control and a third screening seed for R3@256 and R4@256; the current screen uses one seed and omits that confirmation stage.

Preserve COMPONENT / CAPACITY / EITHER / JOINT and the UNDERFIT rule when results arrive. These comparisons constrain parameter-count versus block-form accounts; they do not independently establish a universal d/parameters law or remove the missing-projection confound.

The remaining narrow-DiT PD2 cells, especially h = 64 with FFN interior 256, are also open in this snapshot. Predictions are not observations.

### Proposed follow-up experiments (not yet run)

1. **Intact-DiT expansion sweep:** retain attention, tokens, conditioning, residuals, initialization scheme, and training recipe. Compare h -> r*h -> h at r = 1,2,3,4, keeping both linear projections and the same activation. Measure whether the response is gradual or sharp.
2. **Separate projection from width:** at expansion 1, compare h -> h -> h against the current one-projection R4. Use parameter controls to test the role of learned output recombination.
3. **Track population learning and copying over time:** report signal/null errors, alpha, projected copying, training/test losses, and censoring. Extend selected runs and compare matched population-score quality as well as matched steps. Account for training-compute differences when assessing practical efficiency.
4. **Validate a useful image-model intervention:** test the intact-DiT change on real latents, with reconstruction identity and independent-reference image quality. Check whether residual latent noise and decoder sensitivity alter copying detection.
5. **Require prediction beyond fitted cells:** test held-out width/expansion/dimension combinations and a representation or gradient-interference readout. In-sample curve collapse is insufficient to identify a mechanism.

## 10. Significance and ICML framing

The most interesting observation is the large copying reduction accompanied by improved synthetic population-score accuracy. The task-load controls, architecture dependence, and detector controls give the project material beyond the generic observation that large networks memorize small datasets.

Current claims should stay scoped to the measured constructions, metrics, and budgets. The December results do not yet deliver a clean mechanism, a discrete transition, or a demonstrated quality-preserving nonmemorizing DiT. A plausible paper would center how latent dimension interacts with denoiser architecture and the denoising task, with the RFNN operating-point account presented as a separate limited model.

**Working ICML readiness assessment:** currently borderline, leaning weak reject on the present mechanistic framing. A plausible weak-accept case could emerge from discriminating controls and intact-DiT validation. This is a subjective research assessment, not an acceptance probability or an actual reviewer score. The main uncertainty is novelty and explanatory value, rather than whether the measured block replacement has a large effect.

Relevant positioning includes [Bonnaire et al., training-time memorization](https://arxiv.org/abs/2505.17638), [Ye et al., population/empirical-score capacity separations](https://arxiv.org/abs/2511.03202), and [Urfin et al., spectral bias and trained-network interventions](https://arxiv.org/abs/2609.35377). Distinguish any new mechanism or validated intervention from these accounts.

Earlier real-data spectral clocks were calibrated diagnostics and did not consistently beat dimension-only timing baselines on held-out widths. They should not carry an independent predictive-mechanism claim.

## 11. Source map and handoff cautions

| Need | Repository source |
|---|---|
| Chronological results, deviations, last recorded status | [ICML_RESULTS.md](ICML_RESULTS.md) |
| Synthetic detector controls | [E2_RESULTS.md](E2_RESULTS.md), [copy-test CSV](e2_results.csv) |
| Earlier control/architecture program | [DIT_PLAN.md](DIT_PLAN.md), [results log](ICML_RESULTS.md) |
| MLP width/latent grid | [PD1 protocol](PHASE_DIAGRAM_PREREG.md), [cells](pd1_runs/analysis/pd1_readouts_cells.csv), [checkpoint CSV](pd1_runs/analysis/pd1.csv) |
| Generalization diagnostics | [PD1 generalization](pd1_runs/analysis/pd1_generalization.md) |
| MLP extension and partial DiT sweep | [PD2 protocol](PD2_PREREG.md), [MLP CSVs](pd2_runs/analysis/ml6/), [DiT CSVs](pd2_runs/analysis/ml7/) |
| Ladder design, thresholds, pending controls | [LADDER_PREREG.md](LADDER_PREREG.md) |
| Current one-seed causal screen | [FFN_CAUSAL_SCREEN.md](FFN_CAUSAL_SCREEN.md) |
| Current screen readout snapshot | [PD4_RESULTS.md](pd4_runs/PD4_RESULTS.md) |
| Ladder evidence | [readout](pd3_runs/analysis/pd3_readouts.md), [cells](pd3_runs/analysis/pd3_readouts_cells.csv), [checkpoints](pd3_runs/analysis/pd3_all.csv) |
| Architectures | [ladder code](scripts/synthetic_ladder.py), [DiT/variants](scripts/synthetic_variants.py) |
| Alpha, score error, copying definitions | [analyzer](scripts/synthetic_variant_analyze.py) |
| Image protocols and VAE recipe correction | [REAL_LATENT_PREREG.md](REAL_LATENT_PREREG.md) |
| Real-latent width results | [RL2 metrics](rl2_runs/), [protocol and conventions](REAL_LATENT_PREREG.md) |

When updating this file, retain sample counts, horizons, censoring, and metric definitions. Recompute partial aggregates from per-run files before changing claims. Preserve preregistered labels separately from later interpretation. Mark proposed experiments and missing results explicitly. This context update revises the evidence synthesis; it does not alter experimental code, raw results, or historical preregistrations.
