# Regression results across all eight models

The four benchmarks are GCN, GAT, GIN and TransformerConv. Our methods are PNA, GPS, PNA–GPS and PNA–GPS with peak flow. [Performance figures and captions](README.md#performance-figures)

## Within-grid regression

Test scores are means ± sample standard deviations across five matched splits. Each model used 20 epochs and a batch size of eight. Bold marks the best mean on each grid.

### MSE (lower is better)

| Method | IEEE24 | IEEE39 | UK |
|---|---:|---:|---:|
| GCN | 0.0017549 ± 0.0002679 | 0.0002937 ± 0.0000786 | 0.0024270 ± 0.0003030 |
| GAT | 0.0017454 ± 0.0002677 | 0.0002925 ± 0.0000692 | 0.0024417 ± 0.0003201 |
| GIN | 0.0016978 ± 0.0003102 | 0.0002915 ± 0.0000700 | 0.0024307 ± 0.0003117 |
| TransformerConv | 0.0016747 ± 0.0002639 | **0.0002909 ± 0.0000704** | 0.0024231 ± 0.0003023 |
| PNA | 0.0017585 ± 0.0002681 | 0.0002958 ± 0.0000722 | 0.0024187 ± 0.0002698 |
| GPS | **0.0015494 ± 0.0002759** | 0.0002927 ± 0.0000729 | 0.0024543 ± 0.0004021 |
| PNA–GPS | 0.0016156 ± 0.0002779 | 0.0002916 ± 0.0000701 | **0.0024023 ± 0.0002788** |
| PNA–GPS with peak flow | 0.0015921 ± 0.0002736 | 0.0002925 ± 0.0000710 | 0.0024138 ± 0.0002676 |

### Batchwise R² (higher is better)

| Method | IEEE24 | IEEE39 | UK |
|---|---:|---:|---:|
| GCN | -0.0743 ± 0.0082 | -0.7488 ± 0.7745 | -0.0120 ± 0.0027 |
| GAT | -0.0658 ± 0.0209 | -0.4027 ± 0.3611 | -0.0123 ± 0.0037 |
| GIN | 0.0276 ± 0.0922 | -0.3986 ± 0.3121 | -0.0123 ± 0.0034 |
| TransformerConv | 0.0488 ± 0.0255 | -0.5653 ± 0.3331 | -0.0125 ± 0.0032 |
| PNA | -0.0734 ± 0.0068 | **-0.2058 ± 0.0827** | -0.0119 ± 0.0009 |
| GPS | 0.1800 ± 0.0381 | -0.2176 ± 0.1010 | **0.0052 ± 0.0168** |
| PNA–GPS | 0.1896 ± 0.0343 | -0.5216 ± 0.4731 | -0.0143 ± 0.0045 |
| PNA–GPS with peak flow | **0.2360 ± 0.0211** | -0.5525 ± 0.4351 | -0.0121 ± 0.0023 |

Individual split scores: [IEEE24](ieee24_matched_regression.md#paired-test-scores-by-split-seed) · [IEEE39](ieee39_matched_regression.md#paired-test-scores-by-split-seed) · [UK](uk_matched_regression.md#paired-test-scores-by-split-seed).

## Cross-grid regression on unseen IEEE118

All models trained on IEEE24, IEEE39 and UK. Seed 0 was evaluated on all 122,500 IEEE118 scenarios. Whole-grid R² uses all scenarios together. Positive-case MAE covers the 6,235 scenarios with nonzero demand loss.

| Model | Test MSE ↓ | Test MAE ↓ | Whole-grid R² ↑ | Positive-case MAE ↓ |
|---|---:|---:|---:|---:|
| GCN | 0.000465494 | 0.021089 | −112.579 | 0.015446 |
| GAT | 0.00748200 | 0.076408 | −1824.588 | 0.069444 |
| GIN | 0.00728692 | 0.084948 | −1776.989 | 0.076529 |
| TransformerConv | 0.00629289 | 0.062572 | −1534.447 | 0.058576 |
| PNA | 0.0000185166 | 0.004033 | −3.518 | 0.002928 |
| GPS | 0.0000131530 | 0.003296 | −2.209 | 0.003324 |
| PNA–GPS | 0.00881132 | 0.092376 | −2148.937 | 0.112536 |
| PNA–GPS with peak flow | 0.00689168 | 0.074194 | −1680.550 | 0.066766 |
| Constant source-training mean | 0.0000577623 | 0.007422 | −13.094 | 0.003343 |
| Always zero | 0.00000419744 | 0.000315 | −0.024 | 0.006183 |

[Cross-grid setup and interpretation](ieee118_cross_grid_hybrid.md)
