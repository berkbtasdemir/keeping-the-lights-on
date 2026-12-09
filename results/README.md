# Agaton’s handoff — predicting demand not served

## Insight and result for the post

We hypothesized that averaging bus embeddings across a grid could hide an extreme flow on one surviving line. We combined PNA’s local aggregation with GPS attention and gave the prediction head direct access to the largest standardized line-flow magnitude. On IEEE24, adding this one scalar raised the hybrid’s mean batchwise R² from **0.1896 to 0.2360**. The peak-flow hybrid beat GCN, GAT, GIN and TransformerConv on both MSE and batchwise R² on **all five paired splits**. Plain GPS achieved the lowest mean MSE.

## What we built

Each GPS block uses PNA to summarize connected buses and lines through mean, standard deviation, minimum and maximum messages, scaled by bus degree. Four-head attention lets each bus also receive information from distant buses in the same grid. At readout, the optional peak-flow feature is the maximum of √(z(P)² + z(Q)²) over surviving lines, where P and Q are active and reactive flow and the z-scores use training statistics. It measures an outlying flow in the input scenario. The bare hybrid provides the ablation. [Model implementation](../code/gnn/model.py) · [Peak-flow implementation](../code/train_cross_grid.py)

## Experiment setup for the post

We predicted the fraction of electricity demand left unserved after an outage. For within-grid regression on IEEE24, IEEE39 and UK, we matched the team’s four GNN benchmarks on five seeded 85/5/10 splits, 20 epochs, batch size eight, three layers, hidden width 16, mean pooling and upstream batchwise scoring. Pairing the splits let us compare architectures on the same outage scenarios. To test transfer, we trained on IEEE24, IEEE39 and UK, selected checkpoints using source-grid validation MSE, and scored all 122,500 scenarios on unseen IEEE118. All eight models shared this second protocol, including max pooling, source-only normalization and whole-grid scoring. Transfer results cover one seed and one held-out grid.

## Numbers to use

| Experiment | Finding |
|---|---|
| [IEEE24](ieee24_matched_regression.md) | Peak-flow hybrid MSE **0.0015921**, 4.9% below TransformerConv (**0.0016747**). GPS achieved **0.0015494**, 7.5% below TransformerConv. Peak-flow hybrid had the highest batchwise R². |
| [IEEE39](ieee39_matched_regression.md) | TransformerConv retained the lowest mean MSE (**0.0002909**). The bare hybrid reached **0.0002916**. |
| [UK](uk_matched_regression.md) | The bare hybrid had the lowest mean MSE (**0.0024023**), 0.86% below TransformerConv (**0.0024231**), winning four of five paired splits against it. |
| [Unseen IEEE118](ieee118_cross_grid_hybrid.md) | Plain GPS (**0.00001315 MSE**) and PNA (**0.00001852**) beat all four benchmark GNNs. Adding peak flow lowered hybrid MSE from **0.008811 to 0.006892**, but both hybrids substantially overpredicted demand lost. Always predicting zero had the lowest overall MSE (**0.00000420**). |

The linked tables contain individual seeds and standard deviations for within-grid experiments, and MAE, whole-grid R² and positive-DNS MAE for transfer. The strongest supported hybrid claim is the paired IEEE24 result. These experiments did not measure classification performance or identify which lines caused a blackout.

## Reproducing the runs

The repository includes the two training commands, dependency versions and tests. Supply the extracted PowerGraph data directory through `--data`. Local CPU runs were verified. The final Colab, blog, figures and explainability analysis belong to the team’s separate deliverables. [Within-grid command](../README.md#within-grid-benchmark-comparison) · [Cross-grid command](../README.md#cross-grid-dns-regression)
