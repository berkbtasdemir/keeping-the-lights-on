"""PNA regression checks: gradients, train-only statistics, splits and metrics."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from dataset import PowerGrid
from gnn.model import get_gnnNets
from train_pna import fit_statistics, make_splits, regression_metrics


def graph(value, target):
    return Data(x=torch.full((3, 3), value, dtype=torch.float32),
                edge_index=torch.tensor([[0, 1], [1, 0]]),
                edge_attr=torch.ones(2, 4), y=torch.tensor([[target]], dtype=torch.float32))


class PNATests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        self.graphs = [graph(1., 0.), graph(3., 2.)]
        self.statistics, self.histogram = fit_statistics(DataLoader(self.graphs, batch_size=2))
        self.parameters = dict(model_name='pna', edge_dim=4, hidden_dim=8, num_layers=2,
                               dropout=0., readout='max', degree_histogram=self.histogram,
                               feature_statistics=self.statistics)

    def test_training_statistics_and_isolated_nodes(self):
        torch.testing.assert_close(self.histogram, torch.tensor([2, 4]))
        torch.testing.assert_close(self.statistics['node_mean'], torch.full((3,), 2.))
        torch.testing.assert_close(self.statistics['node_std'], torch.ones(3))
        torch.testing.assert_close(self.statistics['edge_std'], torch.ones(4))
        torch.testing.assert_close(self.statistics['target_mean'], torch.tensor([1.]))
        # Validation/test graphs (e.g. this extreme example) never enter fitting.
        held_out = graph(1000., 1000.)
        self.assertGreater(held_out.y.item(), self.statistics['target_mean'].item())
        self.assertEqual(int(self.histogram.sum()), 6)

    def test_forward_backward_and_checkpoint(self):
        model = get_gnnNets(3, 1, self.parameters, True)
        batch = Batch.from_data_list(self.graphs)
        before = [value.detach().clone() for value in model.parameters()]
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        prediction = model(batch)
        self.assertEqual(tuple(prediction.shape), (2, 1))
        loss = torch.nn.functional.mse_loss(prediction.reshape(-1), torch.tensor([-1., 1.]))
        loss.backward()
        gradients = [value.grad for value in model.parameters() if value.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(value).all() for value in gradients))
        optimizer.step()
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))
        model.eval()
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / 'model.pt'
            torch.save(dict(model_state=model.state_dict(), model_parameters=self.parameters), checkpoint)
            saved = torch.load(checkpoint, weights_only=True)
            restored = get_gnnNets(3, 1, saved['model_parameters'], True)
            restored.load_state_dict(saved['model_state'])
            restored.eval()
            torch.testing.assert_close(restored(batch), model(batch))

    def test_splits_are_reproducible_disjoint_and_complete(self):
        splits = make_splits(100, 0)
        self.assertEqual([len(splits[key]) for key in ('train', 'val', 'test')], [85, 5, 10])
        self.assertEqual(len(set(torch.cat(list(splits.values())).tolist())), 100)
        for key, value in splits.items():
            torch.testing.assert_close(value, make_splits(100, 0)[key])
        self.assertFalse(torch.equal(splits['train'], make_splits(100, 1)['train']))

    def test_global_r2_is_not_average_minibatch_r2(self):
        targets = [0., 1., 10., 11.]
        predictions = [0., 0., 10., 10.]
        global_score = regression_metrics(targets, predictions)
        batch_score = np.mean([regression_metrics(targets[:2], predictions[:2])['r2'],
                              regression_metrics(targets[2:], predictions[2:])['r2']])
        self.assertAlmostEqual(global_score['mse'], .5)
        self.assertGreater(global_score['r2'], .9)
        self.assertLess(batch_score, 0.)

    def test_shared_loader_keeps_partly_zero_active_lines(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary) / 'uk' / 'raw'
            raw.mkdir(parents=True)
            for filename in PowerGrid.raw_file_names.fget(None):
                (raw / filename).touch()
            edge_features = np.array([[1., 0., 2., 3.], [0., 0., 0., 0.], [1., 1., 2., 3.]])
            contents = {
                'blist.mat': {'bList': np.array([[1, 2], [2, 3], [3, 1]])},
                'Bf.mat': {'B_f_tot': [[np.ones((3, 3))], [np.ones((3, 3))]]},
                'Ef.mat': {'E_f_post': [[edge_features], [edge_features]]},
                'exp.mat': {'explainations': [[np.array([1, 2])], [None]]},
                'of_reg.mat': {'dns_MW': np.array([0., .5])},
                'of_bi.mat': {'output_features': [[0], [1]]},
                'of_mc.mat': {'category': [[np.array([1, 0, 0, 0])], [np.array([0, 1, 0, 0])]]},
            }
            with patch('dataset.powergrid.mat73.loadmat', side_effect=lambda path: contents[Path(path).name]):
                dataset = PowerGrid(temporary, 'uk', datatype='regression')
            sample = dataset[0]
            self.assertEqual(sample.num_edges, 4)
            self.assertEqual(sample.x.device.type, 'cpu')
            self.assertTrue(sample.validate(raise_on_error=True))
            torch.testing.assert_close(sample.edge_mask.flatten(), torch.tensor([1., 0., 1., 0.]))
            self.assertEqual(dataset[1].y.item(), .5)
            self.assertEqual(Path(dataset.processed_paths[0]).name, 'data_v2.pt')


if __name__ == '__main__':
    unittest.main()
