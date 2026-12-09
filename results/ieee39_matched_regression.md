# IEEE39 within-grid DNS regression

Each model used 20 epochs, batch size 8, three layers, 16 hidden channels, and initial learning rate 0.001. Each seeded split contains 23,800 training scenarios, 1,400 validation scenarios, and 2,800 test scenarios. Both MSE and R² follow the upstream batch-averaging convention. The checkpoint is selected by validation batchwise R².

GCN, GAT, GIN and TransformerConv scores were imported from the team’s baseline_runs.csv. PNA, GPS and both hybrid variants use upstream any-zero line removal and unscaled targets. Readout, dropout and weight decay follow the upstream sweep defaults. The optional peak-flow feature uses seed-specific training statistics on the two flow channels. Each new prediction file was checked against the original DNS labels and reconstructed test indices.

## Mean and sample standard deviation over five seeds

| Model | Test MSE | Test batchwise R² |
|---|---:|---:|
| GCN | 0.0002937 ± 0.0000786 | -0.7488 ± 0.7745 |
| GAT | 0.0002925 ± 0.0000692 | -0.4027 ± 0.3611 |
| GIN | 0.0002915 ± 0.0000700 | -0.3986 ± 0.3121 |
| TransformerConv | 0.0002909 ± 0.0000704 | -0.5653 ± 0.3331 |
| PNA | 0.0002958 ± 0.0000722 | -0.2058 ± 0.0827 |
| GPS | 0.0002927 ± 0.0000729 | -0.2176 ± 0.1010 |
| PNA–GPS | 0.0002916 ± 0.0000701 | -0.5216 ± 0.4731 |
| PNA–GPS with peak flow | 0.0002925 ± 0.0000710 | -0.5525 ± 0.4351 |

## Paired test scores by split seed

| Seed | Model | MSE | Batchwise R² |
|---:|---|---:|---:|
| 0 | GCN | 0.00042523 | -0.35576 |
| 0 | GAT | 0.00040546 | -0.84379 |
| 0 | GIN | 0.00040563 | -0.79358 |
| 0 | TransformerConv | 0.00040246 | -1.04953 |
| 0 | PNA | 0.00041095 | -0.19320 |
| 0 | GPS | 0.00041169 | -0.15890 |
| 0 | PNA–GPS | 0.00040713 | -0.54006 |
| 0 | PNA–GPS with peak flow | 0.00040751 | -0.50885 |
| 100 | GCN | 0.00029357 | -1.78166 |
| 100 | GAT | 0.00030079 | -0.18197 |
| 100 | GIN | 0.00029679 | -0.65413 |
| 100 | TransformerConv | 0.00029770 | -0.45855 |
| 100 | PNA | 0.00029990 | -0.24433 |
| 100 | GPS | 0.00029845 | -0.39074 |
| 100 | PNA–GPS | 0.00029742 | -0.53861 |
| 100 | PNA–GPS with peak flow | 0.00029657 | -1.27447 |
| 300 | GCN | 0.00026998 | -0.13111 |
| 300 | GAT | 0.00026943 | -0.14490 |
| 300 | GIN | 0.00027039 | -0.12240 |
| 300 | TransformerConv | 0.00027851 | -0.14095 |
| 300 | PNA | 0.00027980 | -0.15958 |
| 300 | GPS | 0.00026855 | -0.17312 |
| 300 | PNA–GPS | 0.00026904 | -0.15641 |
| 300 | PNA–GPS with peak flow | 0.00027793 | -0.28620 |
| 700 | GCN | 0.00026268 | -1.36877 |
| 700 | GAT | 0.00026488 | -0.74635 |
| 700 | GIN | 0.00026805 | -0.31634 |
| 700 | TransformerConv | 0.00026542 | -0.49746 |
| 700 | PNA | 0.00027552 | -0.10782 |
| 700 | GPS | 0.00026934 | -0.22111 |
| 700 | PNA–GPS | 0.00026291 | -1.28092 |
| 700 | PNA–GPS with peak flow | 0.00026528 | -0.54411 |
| 1000 | GCN | 0.00021688 | -0.10688 |
| 1000 | GAT | 0.00022173 | -0.09655 |
| 1000 | GIN | 0.00021688 | -0.10676 |
| 1000 | TransformerConv | 0.00021022 | -0.68023 |
| 1000 | PNA | 0.00021270 | -0.32395 |
| 1000 | GPS | 0.00021553 | -0.14430 |
| 1000 | PNA–GPS | 0.00022129 | -0.09176 |
| 1000 | PNA–GPS with peak flow | 0.00021521 | -0.14882 |
