# v0.8 changes relative to v0.7.1

- Preserve all old commands, outputs and v0.7.1 float64 probability-normalization fix.
- Add per-held-out-donor selected genes and F scores to robustness reports.
- Add selection frequency summaries and heatmap across outer donor refits.
- Add logistic class-wise standardized coefficients from training-only refit; distinguish calibration ensemble.
- Add IFN feature-selection audit comparing A vs B with probability differences.
- Add separate `ifn-audit` CLI with matched K-feature forced IFN vs excluded IFN models, training-only selection/tuning/calibration.
- Add per-donor comparison and visualization of CTRL vs STIM for those two arms.
- 44 automated tests passed in development environment; run again on target Windows machine.
- Include synthetic examples; no Kang v0.8 experiment is claimed or bundled.
