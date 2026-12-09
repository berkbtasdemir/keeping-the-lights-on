# Cross-grid DNS regression on unseen IEEE118

We trained each model on 96,475 scenarios from IEEE24, IEEE39, and UK. We selected its checkpoint by MSE on 5,675 separate source-grid validation scenarios and scored all 122,500 IEEE118 scenarios. All models used seed 0, 20 epochs, batch size 8, three layers, hidden width 16, max graph pooling, Adam at 0.001, and normalization fitted exclusively to the source training data. These runs measure transfer to an unseen topology. The within-grid experiments use a different protocol, including mean pooling and batchwise R².

## Method and motivation

A bus can be affected by flows on adjacent lines and by outages several hops away. We therefore replaced the local GINE operator inside each GPS block with edge-aware PNA, retaining four-head self-attention within each graph. PNA aggregates the mean, standard deviation, minimum, and maximum of incoming messages with degree-based scaling derived from the source training graphs. To test whether the model benefits from direct access to an extreme line flow, we optionally concatenate one scalar to the pooled graph embedding: the largest two-channel flow magnitude after source standardization. The distributed rating channel contains negative values, so the scalar is interpreted as a flow outlier score.

## Results

R² is computed over the entire target grid. Positive-case MAE covers the 6,235 scenarios with DNS above zero. All eight GNNs used identical source split indices. All eight prediction arrays matched the ordered raw target labels and reproduced the reported metrics.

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

The peak-flow feature reduced the hybrid's MSE by 21.8% in this run. Both hybrid variants systematically overpredicted demand lost. With peak flow, the mean prediction was 0.07451 against an observed mean of 0.000315. Plain GPS and PNA both beat all four benchmark GNNs on MSE. GPS achieved the lowest MSE among the GNNs, and plain PNA achieved the lowest positive-case MAE. The zero predictor achieved the lowest overall MSE. This experiment covers one held-out topology and one seed.
