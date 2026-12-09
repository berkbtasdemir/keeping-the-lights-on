# Within-grid demand-not-served regression

Five paired seeds per grid, 20 epochs, batch size 8, three layers, hidden width 16 and mean graph pooling. Comparators are the team's GCN, GAT, GIN and TransformerConv runs.

- [IEEE24](ieee24_matched_regression.md) — GPS beat all four baselines on both MSE and batchwise R² on every seed. Its mean MSE was 7.5% lower than TransformerConv's.
- [IEEE39](ieee39_matched_regression.md) — TransformerConv had the lowest mean MSE. PNA had the highest mean batchwise R² (−0.2058). All six mean R² values were negative.
- [UK](uk_matched_regression.md) — PNA had the lowest mean MSE, 0.18% below TransformerConv, with a lower MSE on two of five paired seeds. GPS had the highest mean batchwise R² (0.0052).

The clearest repeatable improvement was GPS on IEEE24. The architecture ranking varied by grid.
