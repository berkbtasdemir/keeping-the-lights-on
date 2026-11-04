"""Train/evaluate PNA for DNS regression, using the shared PowerGrid loader.

Default: UK, 20 epochs, CPU. Real-data processing is cached under runs/pna_data;
an existing raw directory can be linked with --raw_dir without copying the data.
Only training graphs determine degree and feature/target normalization statistics.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from torch_geometric.utils import degree

from dataset import PowerGrid
from gnn.model import get_gnnNets
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_splits(count, seed):
    if count < 40:
        raise ValueError("At least 40 graphs are needed for train/validation/test splits")
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    train_end, val_end = int(.85 * count), int(.90 * count)
    return {'train': order[:train_end], 'val': order[train_end:val_end], 'test': order[val_end:]}


def fit_statistics(loader):
    """Streaming population statistics and in-degree histogram from TRAIN only."""
    sums, squares, counts = {}, {}, {}
    histogram = torch.zeros(1, dtype=torch.long)
    for batch in loader:
        for key, values in [('node', batch.x), ('edge', batch.edge_attr),
                            ('target', batch.y.reshape(-1, 1))]:
            values = values.double()
            if key not in sums:
                sums[key] = torch.zeros(values.shape[1], dtype=torch.float64)
                squares[key] = torch.zeros_like(sums[key])
                counts[key] = 0
            sums[key] += values.sum(dim=0)
            squares[key] += values.square().sum(dim=0)
            counts[key] += len(values)
        degrees = degree(batch.edge_index[1], num_nodes=batch.num_nodes, dtype=torch.long)
        current = torch.bincount(degrees)
        if len(current) > len(histogram):
            histogram = torch.nn.functional.pad(histogram, (0, len(current) - len(histogram)))
        histogram[:len(current)] += current
    statistics = {}
    for key in sums:
        if counts[key] == 0:
            raise ValueError(f"Training data has no {key} values")
        mean = sums[key] / counts[key]
        variance = (squares[key] / counts[key] - mean.square()).clamp_min(0)
        std = variance.sqrt()
        # Constant feature columns remain zero after centering.
        std = torch.where(std > 1e-8, std, torch.ones_like(std))
        statistics[f'{key}_mean'] = mean.float()
        statistics[f'{key}_std'] = std.float()
    if not all(torch.isfinite(value).all() for value in statistics.values()):
        raise ValueError("Nonfinite training statistics; check the raw data")
    return statistics, histogram


def regression_metrics(targets, predictions):
    """Compute once over all graphs, never average minibatch R² values."""
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
    if not np.isfinite(targets).all() or not np.isfinite(predictions).all():
        raise ValueError("Nonfinite predictions or targets")
    mse = float(mean_squared_error(targets, predictions))
    return {'mse': mse, 'rmse': float(np.sqrt(mse)),
            'mae': float(mean_absolute_error(targets, predictions)),
            'r2': float(r2_score(targets, predictions)), 'graphs': len(targets)}


@torch.no_grad()
def evaluate(model, loader, statistics, device):
    model.eval()
    targets, predictions = [], []
    target_mean = float(statistics['target_mean'].item())
    target_std = float(statistics['target_std'].item())
    for batch in loader:
        batch = batch.to(device)
        prediction = model(batch).reshape(-1) * target_std + target_mean
        targets.append(batch.y.reshape(-1).cpu().numpy())
        predictions.append(prediction.cpu().numpy())
    targets, predictions = np.concatenate(targets), np.concatenate(predictions)
    return regression_metrics(targets, predictions), targets, predictions


def get_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset_name', choices=list(PowerGrid.names), default='uk')
    parser.add_argument('--raw_dir', type=Path, help='Existing directory containing Bf.mat, Ef.mat, etc.')
    parser.add_argument('--data_save_dir', type=Path, default=PROJECT_ROOT / 'runs/pna_data')
    parser.add_argument('--out_dir', type=Path)
    parser.add_argument('--num_epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--hidden_dim', type=int, default=32)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.)
    parser.add_argument('--readout', choices=['mean', 'sum', 'max'], default='max')
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--weight_decay', type=float, default=0.)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cpu')
    args = parser.parse_args()
    for key in ('num_epochs', 'batch_size', 'hidden_dim', 'num_layers', 'threads'):
        if getattr(args, key) <= 0:
            parser.error(f'--{key} must be positive')
    if not 0 <= args.dropout < 1:
        parser.error('--dropout must be in [0, 1)')
    if args.lr <= 0 or args.weight_decay < 0:
        parser.error('Learning rate must be positive and weight decay nonnegative')
    return args


def main():
    args = get_arguments()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is not available on this machine; use --device cpu')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS is not available in this execution environment; use --device cpu')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    output = args.out_dir or PROJECT_ROOT / 'runs' / f'pna_{args.dataset_name}_seed{args.seed}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}'
    output = output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite existing results: {output}')

    dataset_root = args.data_save_dir.expanduser().resolve() / args.dataset_name
    raw = dataset_root / args.dataset_name / 'raw'
    if args.raw_dir:
        source = args.raw_dir.expanduser().resolve()
        for filename in PowerGrid.raw_file_names.fget(None):
            if not (source / filename).is_file():
                raise FileNotFoundError(f'Missing raw file: {source / filename}')
        if raw.exists() and raw.resolve() != source:
            raise ValueError(f'{raw} already points to different raw data')
        if not raw.exists():
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.symlink_to(source, target_is_directory=True)
    if not raw.is_dir():
        raise FileNotFoundError(f'No raw data in {raw}; pass --raw_dir /path/to/uk/uk/raw')

    started = time.perf_counter()
    print(f'Loading {args.dataset_name} DNS regression data on {device}...', flush=True)
    dataset = PowerGrid(str(dataset_root), args.dataset_name, datatype='regression')
    splits = make_splits(len(dataset), args.seed)
    subsets = {name: Subset(dataset, indices.tolist()) for name, indices in splits.items()}
    loaders = {name: DataLoader(subset, batch_size=args.batch_size, shuffle=False)
               for name, subset in subsets.items()}
    print(f'Graphs: {len(dataset)}; split sizes: { {key: len(value) for key, value in splits.items()} }', flush=True)
    statistics, histogram = fit_statistics(loaders['train'])
    preprocessing_seconds = time.perf_counter() - started
    training_loader = DataLoader(subsets['train'], batch_size=args.batch_size, shuffle=True,
                                 generator=torch.Generator().manual_seed(args.seed))
    model_parameters = {
        'model_name': 'pna', 'edge_dim': dataset.num_edge_features,
        'hidden_dim': args.hidden_dim, 'num_layers': args.num_layers,
        'dropout': args.dropout, 'readout': args.readout,
        'degree_histogram': histogram, 'feature_statistics': statistics,
    }
    model = get_gnnNets(dataset.num_node_features, 1, model_parameters, True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=5)
    target_mean = statistics['target_mean'].to(device)
    target_std = statistics['target_std'].to(device)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(splits, output / 'split_indices.pt')
    configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    configuration.update(
        out_dir=str(output), processed_file=dataset.processed_paths[0],
        split_ratios=[.85, .05, .10], torch_version=str(torch.__version__),
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        preprocessing_seconds=preprocessing_seconds,
        statistics={key: value.tolist() for key, value in statistics.items()},
        degree_histogram=histogram.tolist(),
        target_scale='dataset-provided dns_MW values; no claim of physical MW rescaling',
        cache_version='data_v2.pt: remove lines only when all four edge features are zero',
    )
    (output / 'config.json').write_text(json.dumps(configuration, indent=2) + '\n')
    print(f'Preprocessing: {preprocessing_seconds:.1f}s; model parameters: {configuration["parameters"]}; output: {output}', flush=True)
    best_mse, best_epoch = float('inf'), 0
    training_started = time.perf_counter()
    for epoch in range(1, args.num_epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        squared_error, count = 0., 0
        for batch in training_loader:
            batch = batch.to(device)
            labels = (batch.y.reshape(-1) - target_mean) / target_std
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch).reshape(-1)
            loss = torch.nn.functional.mse_loss(prediction, labels)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            squared_error += float(loss.detach()) * batch.num_graphs
            count += batch.num_graphs
        validation, _, _ = evaluate(model, loaders['val'], statistics, device)
        scheduler.step(validation['mse'])
        if validation['mse'] < best_mse:
            best_mse, best_epoch = validation['mse'], epoch
            torch.save({'model_state': model.state_dict(), 'model_parameters': model_parameters,
                        'statistics': statistics, 'epoch': epoch, 'validation': validation}, output / 'best.pt')
        record = {'epoch': epoch, 'train_mse': squared_error / count * float(target_std.item()) ** 2,
                  'val': validation, 'lr': optimizer.param_groups[0]['lr'],
                  'seconds': time.perf_counter() - epoch_started, 'best_epoch': best_epoch}
        with (output / 'history.jsonl').open('a') as handle:
            handle.write(json.dumps(record) + '\n')
        print(f"Epoch {epoch:02}/{args.num_epochs} | train MSE {record['train_mse']:.6g} | val MSE {validation['mse']:.6g} | val R2 {validation['r2']:.4f} | {record['seconds']:.1f}s | best {best_epoch}", flush=True)

    training_seconds = time.perf_counter() - training_started
    checkpoint = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state'])
    metrics, targets, predictions = evaluate(model, loaders['test'], statistics, device)
    # The constant comparator uses only the training-set mean.
    constant = np.full_like(targets, float(statistics['target_mean'].item()))
    results = {'grid': args.dataset_name, 'task': 'DNS regression', 'model': 'PNA',
               'seed': args.seed, 'epochs': args.num_epochs, 'best_epoch': best_epoch,
               'validation_at_best': checkpoint['validation'], 'test': metrics,
               'training_mean_predictor_test': regression_metrics(targets, constant),
               'test_positive_targets': int((targets > 0).sum()),
               'preprocessing_seconds': preprocessing_seconds, 'training_seconds': training_seconds,
               'total_seconds': time.perf_counter() - started,
               'target_scale': configuration['target_scale'],
               'note': 'Single-seed PNA run; not a reproduction or proof of beating published baselines.'}
    (output / 'metrics.json').write_text(json.dumps(results, indent=2) + '\n')
    np.savetxt(output / 'test_predictions.csv',
               np.column_stack([splits['test'].numpy(), targets, predictions]),
               delimiter=',', header='graph_index,target,prediction', comments='', fmt=['%d', '%.10g', '%.10g'])
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
