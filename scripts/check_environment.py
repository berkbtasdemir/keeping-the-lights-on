"""Run an offline GraphGym training/validation/test cycle on synthetic graphs."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

# Keep matplotlib's cache writable in restricted environments.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cs224w-matplotlib"))

import torch
import torch_geometric
from torch_geometric import seed_everything
from torch_geometric.data import Data
from torch_geometric.graphgym.config import cfg, set_cfg, assert_cfg
from torch_geometric.graphgym.imports import pl
from torch_geometric.graphgym.model_builder import GraphGymModule
from torch_geometric.graphgym.train import train
from torch_geometric.loader import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SmokeDataModule(pl.LightningDataModule):
    def __init__(self):
        super().__init__()
        graphs = []
        edges = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]])
        for index in range(32):
            label = index % 2
            graphs.append(Data(x=torch.randn(4, 3) + label, edge_index=edges,
                               edge_attr=torch.randn(8, 4), y=torch.tensor([label])))
        self.graphs = graphs

    def train_dataloader(self):
        return DataLoader(self.graphs[:16], batch_size=cfg.train.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.graphs[16:24], batch_size=cfg.train.batch_size)

    def test_dataloader(self):
        return DataLoader(self.graphs[24:], batch_size=cfg.train.batch_size)


class CheckedGraphGymModule(GraphGymModule):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.losses = {"train": [], "val": [], "test": []}

    def _shared_step(self, batch, split):
        outputs = super()._shared_step(batch, split)
        loss = float(outputs["loss"].detach())
        if not torch.isfinite(torch.tensor(loss)):
            raise RuntimeError(f"Nonfinite {split} loss: {loss}")
        self.losses[split].append(loss)
        return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, default=PROJECT_ROOT / "config/graphgym_smoke.yaml")
    args = parser.parse_args()
    set_cfg(cfg)
    cfg.merge_from_file(args.cfg)
    assert_cfg(cfg)
    cfg.share.dim_in = 3
    cfg.share.dim_out = 2
    cfg.share.num_splits = 3
    cfg.out_dir = str(PROJECT_ROOT / cfg.out_dir)
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.seed)
    torch.set_num_threads(1)
    # GraphGym uses one output logit for binary classification.
    model = CheckedGraphGymModule(dim_in=3, dim_out=1, cfg=cfg)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    train(model, SmokeDataModule(), logger=False, trainer_config={
        "logger": False, "enable_progress_bar": False,
        "enable_model_summary": False,
        "num_sanity_val_steps": 0,
    })
    if not all(model.losses.values()):
        raise RuntimeError("GraphGym did not execute all train/validation/test stages")
    if not any(not torch.equal(old, new.detach()) for old, new in zip(before, model.parameters())):
        raise RuntimeError("The optimizer did not update the model parameters")
    result = {"status": "passed", "python": sys.version.split()[0],
              "torch": torch.__version__, "pyg": torch_geometric.__version__,
              "lightning": pl.__version__, "device": cfg.accelerator,
              "losses": model.losses,
              "note": "Synthetic environment check; these losses are not PowerGraph benchmark results."}
    output = Path(cfg.out_dir) / "environment_check.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
