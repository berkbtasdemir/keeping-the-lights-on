# keeping-the-lights-on

[All model results](results/all_results.md) · [Performance figures and handoff](results/README.md#performance-figures)


This project builds on [PowerGraph-Graph](https://github.com/PowerGraph-Datasets/PowerGraph-Graph) by Varbella et al. (*PowerGraph: A power grid benchmark dataset for graph neural networks*, [arXiv:2402.02827](https://arxiv.org/abs/2402.02827)), licensed under CC BY 4.0.

## PowerGraph-graph: Benchmarking GNN datasets for PowerGrids - graph-level tasks

Traditional methods for simulating cascading failures in power grids are computationally expensive and use historical blackout datasets that are scarce and incomplete. To address this limitation, we propose to use machine learning models, specifically Graph Neural Networks (GNNs), to instantly detect cascading failures from the pre-outage state of the system. The lack of publicly available GNN datasets for power grid applications has motivated us to develop a new graph dataset. This dataset, designed for graph-level tasks and ranging in size from small to medium, fills a gap in the OGB taxonomy for graph datasets. It is tailored to the society domain, where no public GNN graph property prediction datasets are currently available. Furthermore, we provide explainability masks. Currently, no real graph dataset for graph-level application can be used to benchmark explainability models.

With the InMemoryDatasets Class, we generate the GNN datasets for the UK, IEEE24, IEEE39, IEEE118 power grids. We use **InMemoryDataset** class of Pytorch Geometric.

## Installation

Use Python 3.11 in an isolated environment. The pinned setup was verified on Apple Silicon macOS with CPU: PyTorch 2.5.1, PyG 2.6.1, and Lightning 2.2.5. Linux/CUDA execution has not been verified here.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python scripts/check_environment.py
```

The check runs one GraphGym training/validation/test epoch on small synthetic graphs and verifies finite losses and parameter updates. It writes `runs/graphgym_smoke/environment_check.json`. This verifies the environment for issue #4; it does not implement project models or reproduce PowerGraph baselines. See the [GraphGym documentation](https://pytorch-geometric.readthedocs.io/en/latest/advanced/graphgym.html).

## Prerequisites and data structure

The cascading-failure dataset is available from the authors' [PowerGraph Figshare page](https://figshare.com/articles/dataset/PowerGraph/22820534) as `dataset_cascades.zip` (~58 MB compressed, ~2.7 GB uncompressed):

```bash
curl -L --fail -o dataset_cascades.zip "https://ndownloader.figshare.com/files/50083479"
unzip dataset_cascades.zip -d data
```

An existing extracted local copy is at `../powergraph/dataset_cascades`. Dataset loading and processing are handled separately in issue #1.

Each dataset folder contains the following files:

- `blist.mat`: branch list also called edge order or edge index
- `of_bi.mat`: binary classification labels ($DNS=0$ or  $DNS\neq0$) 
- `of_reg.mat`: regression labels ($DNS$)
- `of_mc.mat`: multi-class labels (see Table 3 in 'PowerGraph: A power grid benchmark dataset for graph neural networks')
- `Bf.mat`: node feature matrix  (Net active power at bus $P_{net}$, Net apparent power at bus $S_{net}$, Voltage magnitude $V$)
- `Ef.mat`: edge feature matrix (Active power flow $P_{i,j}$, Reactive power flow $Q_{i,j}$, Line reactance $X_{i,j}$, Line rating $lr_{i,j}$)
- `exp.mat`: groundtruth explanation (boolean vector assigning value 1 to edges that have undergone the cascading failure)

## Dataset description

| Dataset    |     Name     | Description                    |
| ---------- | :----------: | ------------------------------ |
| IEEE-24    |   `ieee24`   | IEEE-24 (Powergrid dataset)    |
| IEEE-39    |   `ieee39`   | IEEE-39 (Powergrid dataset)    |
| IEEE-118   |  `ieee118`   | IEEE-118 (Powergrid dataset)   |
| UK         |     `uk`     | UK (Powergrid dataset)         |

We have created a graph dataset that models cascading failure events, which are the main cause of blackouts in power grids. To generate a comprehensive dataset for different power grids, we used a physics-based cascading failure model called Cascades. This model simulates how failures propagate in the IEEE24, IEEE39, IEEE118 and UK power grids. The output of the model is the final demand not being served (DNS). Our dataset consists of a large set of power grid states, representing the operating conditions before an outage, and is linked to an initial triggering outage (one or more failed elements). Each power grid state is represented as a graph, with a graph-level label assigned based on the results of the physics-based model. The dataset is designed for various graph-level tasks, such as multi-class classification, binary classification, and regression. Bus and branches are the elements of a power grid, buses include loads and generators which represent the nodes of the graph, while branches include transmission lines and transformers which represent the edges of the graph. We provide three features per node: net active power, net apparent power and voltage magnitude. While the features per edge are four: active power flow, reactive power flow, line reactance and line rating.

## GNN Benchmarking

To test the datasets with different GNN architectures: GCN, GINe, GAT, Transformer and GPS (GINE + global attention, via PyG `GPSConv`), run,

```
python code/train_gnn.py
```

We have the main arguments to control namely

**--model_name**: transformer / gin / gat / gcn / gps

**--heads**: number of global attention heads for `gps` (default 4, must divide `--hidden_dim`)

**--datatype**: binary / multiclass / regression

**--dataset_name**: uk / ieee24 / ieee39 / ieee118


Make sure you have the dataset as per format. Models will be saved as per format (make sure you have the model folder)

```
.
├── code
├── dataset
│ ├── processed
│ ├── raw
| | ├── \*.mat
├──model
| ├──ieee24
| ├──ieee39
| ├──uk
| ├──ieee118
```

Remove the for loop in train_gnn.py if running for a specific **--hidden_dim** and **num_layers**.

The models will be saved in **model** directory


## PNA DNS regression (UK)

`code/train_pna.py` is a separate PyG runner for issue #6; it reuses the shared PowerGrid loader and graph-model interface. The existing baseline runner is unchanged. The default experiment uses UK, two PNA layers, hidden dimension 32, max pooling, Adam (learning rate 0.001), and 20 CPU epochs. PNA combines mean/std/max/min aggregation with identity/amplification/attenuation degree scalers and uses the four line features.

From the repository root, with the environment activated:

```bash
python -m unittest discover -s tests -v
python code/train_pna.py --dataset_name uk \
  --raw_dir ../powergraph/dataset_cascades/uk/uk/raw \
  --num_epochs 20 --num_layers 2 --hidden_dim 32 --batch_size 128 --seed 0 \
  --out_dir runs/pna_uk_20epochs_seed0
```

`--raw_dir` points to an existing directory containing the seven raw MATLAB files; change it to match your machine. Only raw-directory links and processed caches are created under ignored `runs/pna_data/`; source MATLAB files are preserved. The shared loader now removes an initially failed line only when **all four** features are zero. Its CPU cache is named `data_v2.pt`, so previous caches built with the incorrect any-zero test are not reused. Baselines used for comparison must use the same corrected graphs.

The seeded split is 85% train, 5% validation, and 10% test (UK: 54,400 / 3,200 / 6,400 graphs). Node/edge standardization, target standardization, and the PNA degree histogram are fitted on training graphs only. Training minimizes standardized-target MSE; evaluation returns predictions to the dataset-provided `dns_MW` scale. Physical MW units and published-paper MSE comparability must be confirmed before making benchmark claims.

The lowest validation MSE selects the checkpoint; the held-out test split is evaluated after training. MSE, RMSE, MAE, and R² are calculated over all graphs in each evaluation split, and a constant predictor using the training target mean is included as a sanity comparator. This is not a reproduced GNN baseline. Keep preprocessing, splits, metric computation, and tuning budgets consistent when comparing models. One 20-epoch seed is an initial experiment; the paper used 50 epochs and five seeds.

The first full UK run (seed 0, settings above) completed on Apple Silicon CPU in 10.3 minutes including processing. Validation selected epoch 18; the 6,400-graph test split achieved R² **0.90594** and MSE **1.89683e-4** in the dataset-provided label scale. The training-mean comparator had MSE 2.01666e-3. Saved prediction labels were checked against the raw MATLAB labels. These are single-run results; a claim of improving published GNN benchmarks requires the team's matched baseline experiments.

Remaining work for the proposal's baseline comparison:

- Reproduce UK GNN baselines, especially the paper's strongest UK regression model (TransformerConv), with GCN/GAT/GINE as additional references. The constant predictor above is only a sanity comparator.
- Use the same dataset version, corrected `data_v2.pt` processing, and split indices for each paired model comparison. For the current run, reuse `split_indices.pt` or regenerate its 85/5/10 split with seed 0. Fit normalization on training graphs only and align preprocessing across models so its benefit is not attributed solely to PNA.
- Confirm the provided `dns_MW` label scale and any normalization/inverse transformation before comparing MSE with published numbers. Calculate MSE over all evaluation graphs and R² once over their combined targets/predictions; the inherited baseline runner's average of batch-level R² must be corrected for a valid comparison.
- Start with matched 20-epoch experiments, then use comparable tuning budgets, validation-MSE checkpoint selection, and five paired seeds. For a paper-aligned comparison, account for its 50-epoch training and architecture search. Report mean and standard deviation, model size, and runtime alongside scores.
- Choose further PNA settings or longer training using validation results, then evaluate the final selected experiments on held-out test data. Keep the current seed-0 result as an initial experiment, not evidence that every seed or an unseen operating-condition split will perform equally well.

Each output directory contains `config.json` (settings and fitted statistics), `split_indices.pt`, `history.jsonl`, `best.pt`, `metrics.json`, and `test_predictions.csv`. Existing nonempty result directories are never overwritten. Choose a fresh `--out_dir` for another run. To reconstruct the trained model:

```python
import torch
from gnn.model import get_gnnNets  # with code/ on Python's import path
checkpoint = torch.load("runs/pna_uk_20epochs_seed0/best.pt", weights_only=True)
model = get_gnnNets(3, 1, checkpoint["model_parameters"], True)
model.load_state_dict(checkpoint["model_state"])
model.eval()
# The model returns standardized DNS; undo scaling with checkpoint["statistics"].
```

`--device cpu` is the verified default. CUDA/MPS are explicit options and require compatible hardware/operators; these execution paths have not been verified here. Small-graph CPU/GPU timings should be measured rather than assumed.

## Within-grid benchmark comparison

From the repository root, run the two hybrid variants with the original regression trainer:

```bash
python code/train_matched.py --data /path/to/dataset_cascades --grid ieee24 --model pna_gps
python code/train_matched.py --data /path/to/dataset_cascades --grid ieee24 --model pna_gps --peak-flow
```

Use `--grid ieee39` or `--grid uk` for the other matched grids. The default runs five paired seeds and uses the upstream mean readout, raw features and targets, and batchwise metrics. The optional scalar uses only training-split normalization statistics. Completed seed results are reused.

## Cross-grid DNS regression

Run from the repository root with the extracted PowerGraph data. The directory passed to `--data` contains one subdirectory per grid, e.g. `ieee24/ieee24/raw/`.

```bash
python code/train_cross_grid.py --data /path/to/dataset_cascades --holdout ieee118 --model pna_gps --peak-flow
```

Each hybrid layer combines edge-aware PNA messages with attention over the buses of the same graph. The optional readout feature is the maximum Euclidean magnitude of the two source-standardized flow channels across surviving lines. The released rating channel contains negative values, so we interpret this scalar as a flow outlier score. Omit `--peak-flow` for the ablation. The same runner accepts the four benchmarks (`gcn`, `gat`, `gin`, `transformer`) and the original `pna` and `gps` methods. All use the same source-only normalization, max pooling, validation checkpoint rule, and whole-target metrics. Select a different split with `--seed`. CPU is the default. Colab GPU runtimes can request `--device cuda`.

Checkpoints, splits, and per-scenario predictions are written under the ignored `runs/` directory. Use `--out-dir` to choose a fresh directory, including a mounted Google Drive folder in Colab.

## License

This work is licensed under a CC BY 4.0 license.
