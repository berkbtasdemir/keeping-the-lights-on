# Within-grid demand-not-served regression

We compared GCN, GAT, GIN and TransformerConv with PNA, GPS and two PNA–GPS variants on five paired seeds per grid. All eight models used 20 epochs, batch size 8, three layers, hidden width 16, mean graph pooling and the upstream batchwise metrics. Each grid report includes the mean, sample standard deviation and individual seed scores.

- [IEEE24](ieee24_matched_regression.md) — GPS achieved the lowest mean MSE (0.0015494). Adding peak flow to the hybrid increased mean batchwise R² from 0.1896 to 0.2360, the highest of all eight models. The peak-flow hybrid beat every benchmark on both metrics on each of the five splits and reduced mean MSE by 4.9% versus TransformerConv.
- [IEEE39](ieee39_matched_regression.md) — TransformerConv retained the lowest mean MSE (0.0002909), followed closely by GIN (0.0002915) and the bare hybrid (0.0002916). PNA achieved the highest mean batchwise R² (−0.2058).
- [UK](uk_matched_regression.md) — The bare hybrid achieved the lowest mean MSE (0.0024023), 0.86% below TransformerConv (0.0024231), and beat it on four of five splits. Plain GPS achieved the highest mean batchwise R² (0.0052).

The peak-flow feature helped on IEEE24. Its effect on mean MSE reversed on IEEE39 and UK. [Transfer to unseen IEEE118](ieee118_cross_grid_hybrid.md) was evaluated separately with one seed, max pooling and whole-grid metrics.
