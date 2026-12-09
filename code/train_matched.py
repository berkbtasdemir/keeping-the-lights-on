"""Run PNA, GPS or their hybrid through the original PowerGraph within-grid regression trainer."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import InMemoryDataset
from torch_geometric.loader import DataLoader

from train_cross_grid import source_dataset, peak_flow_magnitude
from train_gnn import TrainModel
from train_pna import PROJECT_ROOT, fit_statistics, get_gnnNets, make_splits


class MatchedGraphs(InMemoryDataset):
    """Keep a single copy of graph tensors and attach the seed-specific flow feature."""
    peaks = None

    def get(self, idx):
        graph = super().get(idx)
        if self.peaks is not None:
            graph.peak_flow = self.peaks[idx]
        return graph


def baseline_graphs(dataset):
    # The current loader already removes all-zero lines. The upstream check
    # removes the remaining lines with any zero feature as well.
    graphs = []
    for graph in dataset:
        keep = (graph.edge_attr != 0).all(dim=1)
        graph.edge_attr = graph.edge_attr[keep]
        graph.edge_index = graph.edge_index[:, keep]
        graph.edge_mask = graph.edge_mask[keep]
        graph.y = graph.y.reshape(1)
        graphs.append(graph)
    filtered = MatchedGraphs()
    filtered.data, filtered.slices = filtered.collate(graphs)
    return filtered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=['pna', 'gps', 'pna_gps'])
    parser.add_argument('--grid', default='ieee24', choices=['ieee24','ieee39','uk','ieee118'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 100, 300, 700, 1000])
    parser.add_argument('--peak-flow', action='store_true', help='Use the hybrid peak-flow feature')
    parser.add_argument('--data', type=Path, default=PROJECT_ROOT.parent / 'powergraph/dataset_cascades')
    args = parser.parse_args()
    if args.peak_flow and args.model != 'pna_gps':
        parser.error('--peak-flow requires --model pna_gps')
    variant = args.model + ('_peak_flow' if args.peak_flow else '')
    torch.set_num_threads(1)
    dataset = baseline_graphs(source_dataset(args.data, args.grid))
    for seed in args.seeds:
        out = PROJECT_ROOT / 'runs' / f'matched_{args.grid}_{variant}_{seed}'
        if (out / 'metrics.json').is_file():
            continue
        out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        dataset.peaks = None
        split = make_splits(len(dataset), seed)
        params = dict(model_name=args.model, edge_dim=4, num_layers=3, hidden_dim=16,
                      readout='mean', dropout=.1)
        if args.model in ('pna', 'pna_gps'):
            train = dataset[split['train'].tolist()]
            stats, histogram = fit_statistics(DataLoader(train, batch_size=128))
            params['degree_histogram'] = histogram
            if args.peak_flow:
                # Keep the upstream inputs raw. Standardize only the auxiliary flow feature.
                peaks = []
                for batch in DataLoader(dataset, batch_size=128, generator=torch.Generator()):
                    batch.edge_attr = (batch.edge_attr - stats['edge_mean']) / stats['edge_std']
                    peaks.append(peak_flow_magnitude(batch))
                dataset.peaks = torch.cat(peaks)
                params['peak_flow'] = True
                torch.save(stats, out/'feature_statistics.pt')
        model = get_gnnNets(3, 1, params, True)
        trainer = TrainModel(model, dataset, 'cpu', seed, save_dir=str(out), save_name=args.model,
                             dataloader_params=dict(batch_size=8, seed=seed, random_split_flag=True,
                                                    data_split_ratio=[.85,.05,.10]))
        trainer.train(dict(num_epochs=20, num_early_stop=0), dict(lr=.001, weight_decay=5e-5))
        with torch.no_grad():
            mse, r2, pred, target = trainer.test()
        idx = trainer.loader[0]['test'].dataset.indices
        np.savez_compressed(out/'predictions.npz', idx=idx, target=target.numpy(), prediction=pred.numpy())
        config = dict(grid=args.grid, model=variant, seed=seed, mse=mse, batch_r2=r2,
                      train_graphs=len(trainer.loader[0]['train'].dataset), test_graphs=len(idx),
                      epochs=20, batch_size=8, layers=3, hidden=16, dropout=.1, readout='mean',
                      weight_decay=5e-5, lr=.001, edge_removal='any zero', target_scaling='none')
        (out/'metrics.json').write_text(json.dumps(config,indent=2)+'\n')
        print(config, flush=True)


if __name__ == '__main__':
    main()
