"""Hybrid attention isolation and the standardized peak-flow feature."""
from pathlib import Path
import sys
import unittest

import torch
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from gnn.model import get_gnnNets
from train_cross_grid import peak_flow_magnitude


class HybridTests(unittest.TestCase):
    def test_peak_and_per_graph_attention(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)
        rated = Data(x=torch.randn(3, 3), edge_index=torch.tensor([[0, 1], [1, 2]]),
                     edge_attr=torch.tensor([[3., 4., .1, 10.], [30., 40., .1, 0.]]))
        isolated = Data(x=torch.randn(2, 3), edge_index=torch.empty(2, 0, dtype=torch.long),
                        edge_attr=torch.empty(0, 4))
        batch = Batch.from_data_list([rated, isolated])
        batch.peak_flow = peak_flow_magnitude(batch)
        torch.testing.assert_close(batch.peak_flow, torch.tensor([[50.], [0.]]))
        single = Batch.from_data_list([rated])
        single.peak_flow = peak_flow_magnitude(single)
        for peak in [False, True]:
            params = dict(model_name='pna_gps', edge_dim=4, hidden_dim=8, num_layers=2,
                          readout='max', dropout=0., degree_histogram=torch.tensor([3, 2]),
                          peak_flow=peak)
            model = get_gnnNets(3, 1, params, True).eval()
            predictions = model(batch)
            torch.testing.assert_close(predictions[:1], model(single))
            predictions.sum().backward()
            for parameter in model.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
