# Substantial manuscript reduction

The complete paper was reduced from **109 to 27 PDF pages** (82 pages removed; approximately 75%). The main text still ends on page 9. References occupy pages 9–10, and the appendix occupies pages 11–27. This is a substantive cut, not an appendix toggle or a reduction in font size or margins.

## Retained

- The submitted abstract, byte for byte, and the nine-page main argument.
- Training, data, sampling, and evaluation details; the distinction between synthetic latent-space and real-data pixel-space memorization; VAE identity thresholds; finite horizons and censoring; and the subset-relative FID convention.
- Representative RFNN spectra, the fixed-width/fixed-energy control, and a null-noise robustness sweep. The fixed-q figure remains in the main text; its numerical results and the isotropic control remain in the theory appendix.
- Full-range synthetic memorization and corrected score-error trajectories; width-scaled capacity control; projected-copy and empirical-score-alignment controls; and measured first-layer pre-activations, including the missing initialization checkpoint.
- VAE reconstruction diagnostics, aggregate image memorization/FID curves, the complete real-data 1%, 5%, and 10% hitting-time table with censor counts, and both negative spatial-DiT comparisons.
- Exact finite-dimensional readout dynamics, loss/parameter residual identities, the repository step convention, the exact train–test-gap decomposition, the absolute-alignment requirement, and the distinction between index groups and population/sample alignment.
- Hermite identities, explicitly conditional spectral scales, representative measured calibration, a short exact linear comparison, and real-data diagnostic fits with their dimension-only baseline and transfer failures.

## Removed or consolidated

- Repeated latent-width grids, duplicate final/peak summaries, multiple views of the same spectral sweep, and lengthy figure-by-figure narration.
- VAE training/contact-sheet galleries and individual-width real-data trajectories. The reconstruction and aggregate diagnostics necessary to interpret the main claims remain.
- Speculative regime extensions, the unestablished residual-to-generated-sample bridge, individual-sample eigenvector localization and quantile constructions, proposed-experiment lists, draft-history commentary, and repeated assumptions or algebra.
- Repeated predictor plots and competing derivation narratives. The shortened version distinguishes the released calibrated fit from the separate one-constant diagnostic.

The cut preserves adverse evidence and qualifications. It does not turn conditional spectral approximations into theorems, identify spectral absorption with observed copying, or claim architectural transfer from the MLP to the DiT.

## Integration corrections

1. Main-text pointers now name the supporting material actually retained. The promise of a sampler bridge was removed; the calibration pointer now says representative widths.
2. The RFNN edge ratios were recomputed from the saved seed-42 eigenvalues. Rounded values at d = 5, 10, 20, 40, 100, 200 are 21, 34, 63, 143, 340, 426. The main endpoint and appendix table were reconciled; 426 replaces the earlier 428 endpoint.
3. The CIFAR-10 5% log-slowdown fraction is 0.49: log(1.54) / log(2.52 / 1.04). This replaces 0.46 and explicitly identifies the threshold used.
4. The main signal/null atoms are described as isotropic-center surrogates. The appendix notes that finite fixed centers need not have equal population signal eigenvalues.
5. The methods distinguish DSM training targets from analytic-score evaluation and retain the finite-sample cross term in the recovered score error. The released predictor is described as one global rate plus six ordered thresholds, consistent with the fitting script.
6. Figures can occupy ordinary here/top/bottom/float positions, removing sparse pages. The three-panel VAE diagnostics receive separate full-width rows for legibility. No global font, margin, or line-spacing reduction was applied.

## Validation and limits

- All manuscript inputs, 50 cross-reference targets, 25 cited bibliography keys, and 25 figure dependencies resolve; no duplicate labels were found.
- The frozen abstract SHA-256 is `2ba35c0374704516f7b8cdf9f9bfb60d10efc446dc3f52f5575c3169297c8f38`.
- The complete PDF compiles with pdfLaTeX/BibTeX through latexmk. Final logs have no undefined references/citations, duplicate labels, or overfull boxes. The PDF was rendered and visually checked.
- Numerical spot checks use the existing raw eigenvalues and retained hitting-time table. This editing pass did not rerun model training, independently regenerate the archived real-data spectral summaries, or repeat the earlier external citation audit.
- The existing author TODO for AI disclosure remains visible on page 9. The authors must complete it before submission. The submitted abstract was not revised despite the more carefully qualified body.
- The prior 109-page source and PDF were preserved separately. Only the compact version is included in the new Overleaf package.
