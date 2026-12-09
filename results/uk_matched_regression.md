# UK within-grid DNS regression

Each model used 20 epochs, batch size 8, three layers, 16 hidden channels, and initial learning rate 0.001. Each seeded split contains 54,400 training scenarios, 3,200 validation scenarios, and 6,400 test scenarios. Both MSE and R² follow the upstream batch-averaging convention. The checkpoint is selected by validation batchwise R².

GCN, GAT, GIN and TransformerConv scores were imported from the team’s baseline_runs.csv. PNA, GPS and both hybrid variants use upstream any-zero line removal and unscaled targets. Readout, dropout and weight decay follow the upstream sweep defaults. The optional peak-flow feature uses seed-specific training statistics on the two flow channels. Each new prediction file was checked against the original DNS labels and reconstructed test indices.

## Mean and sample standard deviation over five seeds

| Model | Test MSE | Test batchwise R² |
|---|---:|---:|
| GCN | 0.0024270 ± 0.0003030 | -0.0120 ± 0.0027 |
| GAT | 0.0024417 ± 0.0003201 | -0.0123 ± 0.0037 |
| GIN | 0.0024307 ± 0.0003117 | -0.0123 ± 0.0034 |
| TransformerConv | 0.0024231 ± 0.0003023 | -0.0125 ± 0.0032 |
| PNA | 0.0024187 ± 0.0002698 | -0.0119 ± 0.0009 |
| GPS | 0.0024543 ± 0.0004021 | 0.0052 ± 0.0168 |
| PNA–GPS | 0.0024023 ± 0.0002788 | -0.0143 ± 0.0045 |
| PNA–GPS with peak flow | 0.0024138 ± 0.0002676 | -0.0121 ± 0.0023 |

## Paired test scores by split seed

| Seed | Model | MSE | Batchwise R² |
|---:|---|---:|---:|
| 0 | GCN | 0.00203233 | -0.01420 |
| 0 | GAT | 0.00203388 | -0.01396 |
| 0 | GIN | 0.00202799 | -0.01497 |
| 0 | TransformerConv | 0.00203152 | -0.01433 |
| 0 | PNA | 0.00208004 | -0.01080 |
| 0 | GPS | 0.00206240 | -0.01148 |
| 0 | PNA–GPS | 0.00201945 | -0.01757 |
| 0 | PNA–GPS with peak flow | 0.00206243 | -0.01148 |
| 100 | GCN | 0.00269808 | -0.01264 |
| 100 | GAT | 0.00270648 | -0.01248 |
| 100 | GIN | 0.00270065 | -0.01258 |
| 100 | TransformerConv | 0.00270183 | -0.01256 |
| 100 | PNA | 0.00270457 | -0.01251 |
| 100 | GPS | 0.00265748 | 0.00598 |
| 100 | PNA–GPS | 0.00263172 | -0.02043 |
| 100 | PNA–GPS with peak flow | 0.00264438 | -0.01582 |
| 300 | GCN | 0.00247536 | -0.01125 |
| 300 | GAT | 0.00249604 | -0.01108 |
| 300 | GIN | 0.00247888 | -0.01120 |
| 300 | TransformerConv | 0.00247478 | -0.01126 |
| 300 | PNA | 0.00243217 | -0.01311 |
| 300 | GPS | 0.00226156 | 0.01510 |
| 300 | PNA–GPS | 0.00246793 | -0.01139 |
| 300 | PNA–GPS with peak flow | 0.00246916 | -0.01107 |
| 700 | GCN | 0.00220701 | -0.01417 |
| 700 | GAT | 0.00219758 | -0.01716 |
| 700 | GIN | 0.00220123 | -0.01566 |
| 700 | TransformerConv | 0.00219891 | -0.01652 |
| 700 | PNA | 0.00222192 | -0.01191 |
| 700 | GPS | 0.00223165 | -0.01098 |
| 700 | PNA–GPS | 0.00221854 | -0.01232 |
| 700 | PNA–GPS with peak flow | 0.00221771 | -0.01242 |
| 1000 | GCN | 0.00272237 | -0.00766 |
| 1000 | GAT | 0.00277467 | -0.00701 |
| 1000 | GIN | 0.00274485 | -0.00725 |
| 1000 | TransformerConv | 0.00270867 | -0.00803 |
| 1000 | PNA | 0.00265485 | -0.01134 |
| 1000 | GPS | 0.00305852 | 0.02745 |
| 1000 | PNA–GPS | 0.00267372 | -0.00967 |
| 1000 | PNA–GPS with peak flow | 0.00267512 | -0.00958 |
