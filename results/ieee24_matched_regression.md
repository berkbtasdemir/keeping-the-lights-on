# IEEE24 within-grid DNS regression

Each model used 20 epochs, batch size 8, three layers, 16 hidden channels, and initial learning rate 0.001. Each seeded split contains 18,275 training scenarios, 1,075 validation scenarios, and 2,150 test scenarios. Both MSE and R² follow the upstream batch-averaging convention. The checkpoint is selected by validation batchwise R².

GCN, GAT, GIN and TransformerConv scores were imported from the team’s baseline_runs.csv. PNA, GPS and both hybrid variants use upstream any-zero line removal and unscaled targets. Readout, dropout and weight decay follow the upstream sweep defaults. The optional peak-flow feature uses seed-specific training statistics on the two flow channels. Each new prediction file was checked against the original DNS labels and reconstructed test indices.

## Mean and sample standard deviation over five seeds

| Model | Test MSE | Test batchwise R² |
|---|---:|---:|
| GCN | 0.0017549 ± 0.0002679 | -0.0743 ± 0.0082 |
| GAT | 0.0017454 ± 0.0002677 | -0.0658 ± 0.0209 |
| GIN | 0.0016978 ± 0.0003102 | 0.0276 ± 0.0922 |
| TransformerConv | 0.0016747 ± 0.0002639 | 0.0488 ± 0.0255 |
| PNA | 0.0017585 ± 0.0002681 | -0.0734 ± 0.0068 |
| GPS | 0.0015494 ± 0.0002759 | 0.1800 ± 0.0381 |
| PNA–GPS | 0.0016156 ± 0.0002779 | 0.1896 ± 0.0343 |
| PNA–GPS with peak flow | 0.0015921 ± 0.0002736 | 0.2360 ± 0.0211 |

## Paired test scores by split seed

| Seed | Model | MSE | Batchwise R² |
|---:|---|---:|---:|
| 0 | GCN | 0.00166227 | -0.06649 |
| 0 | GAT | 0.00162318 | -0.06451 |
| 0 | GIN | 0.00158657 | 0.08074 |
| 0 | TransformerConv | 0.00157756 | 0.07177 |
| 0 | PNA | 0.00166421 | -0.06587 |
| 0 | GPS | 0.00148025 | 0.16725 |
| 0 | PNA–GPS | 0.00153872 | 0.20933 |
| 0 | PNA–GPS with peak flow | 0.00152281 | 0.21375 |
| 100 | GCN | 0.00198759 | -0.08572 |
| 100 | GAT | 0.00199079 | -0.08090 |
| 100 | GIN | 0.00189922 | 0.06482 |
| 100 | TransformerConv | 0.00191544 | 0.01186 |
| 100 | PNA | 0.00199003 | -0.08164 |
| 100 | GPS | 0.00180216 | 0.12230 |
| 100 | PNA–GPS | 0.00186778 | 0.15442 |
| 100 | PNA–GPS with peak flow | 0.00180102 | 0.21256 |
| 300 | GCN | 0.00134275 | -0.07959 |
| 300 | GAT | 0.00134273 | -0.07961 |
| 300 | GIN | 0.00121136 | 0.13187 |
| 300 | TransformerConv | 0.00127308 | 0.04086 |
| 300 | PNA | 0.00134563 | -0.07950 |
| 300 | GPS | 0.00113057 | 0.18416 |
| 300 | PNA–GPS | 0.00117905 | 0.16945 |
| 300 | PNA–GPS with peak flow | 0.00115476 | 0.25648 |
| 700 | GCN | 0.00179747 | -0.07174 |
| 700 | GAT | 0.00181324 | -0.07363 |
| 700 | GIN | 0.00180409 | -0.07092 |
| 700 | TransformerConv | 0.00171273 | 0.04542 |
| 700 | PNA | 0.00180507 | -0.07120 |
| 700 | GPS | 0.00153870 | 0.20647 |
| 700 | PNA–GPS | 0.00166053 | 0.17567 |
| 700 | PNA–GPS with peak flow | 0.00165321 | 0.25012 |
| 1000 | GCN | 0.00198422 | -0.06796 |
| 1000 | GAT | 0.00195688 | -0.03013 |
| 1000 | GIN | 0.00198766 | -0.06829 |
| 1000 | TransformerConv | 0.00189477 | 0.07391 |
| 1000 | PNA | 0.00198757 | -0.06893 |
| 1000 | GPS | 0.00179509 | 0.21993 |
| 1000 | PNA–GPS | 0.00183197 | 0.23934 |
| 1000 | PNA–GPS with peak flow | 0.00182858 | 0.24711 |
