"""Leave one PowerGraph grid out for DNS regression. Example: python code/train_cross_grid.py --model pna"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import h5py
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Subset
from torch_geometric.data import Data, Batch
from torch_geometric.nn import global_max_pool

from train_pna import (PROJECT_ROOT, DataLoader, PowerGrid, evaluate, fit_statistics,
                       get_gnnNets, make_splits, regression_metrics)


def source_dataset(data, grid):
    root = PROJECT_ROOT / 'runs/pna_data' / grid
    raw = root / grid / 'raw'
    source = (data / grid / grid / 'raw').resolve(strict=True)
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.symlink_to(source, target_is_directory=True)
    if raw.resolve() != source:
        raise ValueError(f'Existing cache points to different data: {raw}')
    return PowerGrid(str(root), grid, datatype='regression')


def target_batches(raw, batch_size):
    # Read v7.3 MATLAB cells in file order. Stream the evaluation grid to bound memory.
    with ExitStack() as stack:
        def array(filename, key):
            return stack.enter_context(h5py.File(raw / filename, 'r'))[key]
        node = array('Bf.mat', 'B_f_tot')
        edge = array('Ef.mat', 'E_f_post')
        indices = torch.tensor(array('blist.mat', 'bList')[...].T - 1, dtype=torch.long)
        target = array('of_reg.mat', 'dns_MW')[...].reshape(-1)
        node_refs, edge_refs = node[...].reshape(-1), edge[...].reshape(-1)
        if len(node_refs) != len(target) or len(edge_refs) != len(target):
            raise ValueError('Scenario arrays have different lengths')
        for start in range(0, len(target), batch_size):
            graphs = []
            for i in range(start, min(start + batch_size, len(target))):
                x = torch.tensor(node.file[node_refs[i]][...].T, dtype=torch.float32)
                attr = torch.tensor(edge.file[edge_refs[i]][...].T, dtype=torch.float32)
                keep = (attr != 0).any(dim=1)
                lines = indices[keep].T
                graphs.append(Data(x=x, y=torch.tensor([target[i]], dtype=torch.float32),
                                   edge_index=torch.cat([lines, lines.flip([0])], dim=1),
                                   edge_attr=attr[keep].repeat(2, 1)))
            yield Batch.from_data_list(graphs)


def peak_flow_magnitude(batch):
    """Largest standardized P/Q magnitude on any surviving line in each graph."""
    magnitude = torch.linalg.vector_norm(batch.edge_attr[:, :2], dim=1)
    graph = batch.batch[batch.edge_index[0]]
    return global_max_pool(magnitude[:, None], graph, size=batch.num_graphs)


def standardized(batches, stats, peak_flow=False):
    for batch in batches:
        batch.x = (batch.x - stats['node_mean']) / stats['node_std']
        batch.edge_attr = (batch.edge_attr - stats['edge_mean']) / stats['edge_std']
        if peak_flow:
            batch.peak_flow = peak_flow_magnitude(batch)
        yield batch


def save_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['gcn', 'gat', 'gin', 'pna', 'gps', 'pna_gps', 'transformer'], required=True)
    parser.add_argument('--holdout', choices=sorted(PowerGrid.names), default='ieee118')
    parser.add_argument('--data', type=Path, default=PROJECT_ROOT.parent / 'powergraph/dataset_cascades')
    parser.add_argument('--out-dir', type=Path, help='Fresh directory for this run and its predictions')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--peak-flow', action='store_true', help='Add peak standardized flow to the hybrid readout')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA was requested but is unavailable')
    if args.peak_flow and args.model != 'pna_gps':
        parser.error('--peak-flow requires --model pna_gps')
    variant = args.model + ('_peak_flow' if args.peak_flow else '')
    sources = sorted(set(PowerGrid.names) - {args.holdout})
    out = args.out_dir or PROJECT_ROOT / 'runs' / f'cross_grid_{args.holdout}_{variant}_seed{args.seed}'
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    training, validation, splits = [], [], {}
    for grid in sources:
        dataset = source_dataset(args.data, grid)
        split = make_splits(len(dataset), args.seed)
        training.append(Subset(dataset, split['train'].tolist()))
        validation.append(Subset(dataset, split['val'].tolist()))
        splits[grid] = split
    torch.save(splits, out / 'source_splits.pt')
    train = ConcatDataset(training)
    val = DataLoader(ConcatDataset(validation), batch_size=8)
    stats, degrees = fit_statistics(DataLoader(train, batch_size=128))
    generator = torch.Generator().manual_seed(args.seed)
    batches = DataLoader(train, batch_size=8, shuffle=True, generator=generator)
    # Standardize the input batch for every architecture. PNA's internal buffers
    # default to identity when no feature_statistics are passed.
    params = dict(model_name=args.model, edge_dim=4, hidden_dim=16, num_layers=3,
                  readout='max', dropout=0., degree_histogram=degrees, peak_flow=args.peak_flow)
    model = get_gnnNets(3, 1, params, True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=5)
    config = dict(model=variant, device=args.device, readout=params['readout'], seed=args.seed, source_grids=sources, target_grid=args.holdout,
                  train_graphs=len(train), validation_graphs=len(val.dataset),
                  epochs=20, batch_size=8, hidden_dim=16, num_layers=3, initial_lr=.001,
                  normalization='pooled source training graphs', selection='minimum source validation MSE')
    save_json(out / 'config.json', config)
    print(config, flush=True)
    best = float('inf')
    for epoch in range(1, 21):
        start = time.monotonic()
        model.train()
        for batch in standardized(batches, stats, args.peak_flow):
            labels = (batch.y.reshape(-1) - stats['target_mean']) / stats['target_std']
            batch = batch.to(device)
            labels = labels.to(device)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(batch).reshape(-1), labels)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            loss.backward()
            opt.step()
        metrics, _, _ = evaluate(model, standardized(val, stats, args.peak_flow), stats, device)
        scheduler.step(metrics['mse'])
        if metrics['mse'] < best:
            best = metrics['mse']
            path = out / 'best.tmp'
            torch.save(dict(model_state=model.state_dict(), parameters=params, statistics=stats,
                            epoch=epoch), path)
            path.replace(out / 'best.pt')
        record = dict(epoch=epoch, validation=metrics, seconds=time.monotonic()-start)
        with (out / 'history.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        print(record, flush=True)
    ck = torch.load(out / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(ck['model_state'])
    raw = args.data / args.holdout / args.holdout / 'raw'
    metrics, y, pred = evaluate(model, standardized(target_batches(raw, 8), stats, args.peak_flow), stats, device)
    constant = np.full_like(y, stats['target_mean'].item())
    positive = y > 0
    result = dict(**config, best_epoch=ck['epoch'], test=metrics,
                  positive_graphs=int(positive.sum()), positive_mae=float(np.abs(y[positive]-pred[positive]).mean()),
                  constant_positive_mae=float(np.abs(y[positive]-constant[positive]).mean()),
                  source_mean_baseline=regression_metrics(y, constant))
    np.savez_compressed(out / 'target_predictions.npz', target=y, prediction=pred)
    save_json(out / 'metrics.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
