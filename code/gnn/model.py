"""
GNN models, How it is structured and types of GNN models: Transformer, GAT, GCN, GIN, PNA, GPS

"""



import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, NNConv, GINEConv, TransformerConv, PNAConv, GPSConv
from torch_geometric.data.batch import Batch
from torch_geometric.nn.pool import global_mean_pool, global_add_pool, global_max_pool


def get_gnnNets(input_dim, output_dim, model_params, graph_regression):
    models = {
        "gcn": GCN, "gat": GAT, "gin": GIN, "transformer": TRANSFORMER,
        "pna": PNA, "gps": GPS, "pna_gps": PNA_GPS,
        "base": GNN_basic,
    }
    name = model_params["model_name"].lower()
    if name not in models:
        raise ValueError(f"Unknown model {name!r}. Choose from {', '.join(models)}")
    return models[name](input_dim, output_dim, model_params, graph_regression)


def identity(x: torch.Tensor, batch: torch.Tensor):
    return x


def cat_max_sum(x, batch):
    node_dim = x.shape[-1]
    bs = max(torch.unique(batch)) + 1
    num_node = int(x.shape[0] / bs)
    x = x.reshape(-1, num_node, node_dim)
    return torch.cat([x.max(dim=1)[0], x.sum(dim=1)], dim=-1)


def get_readout_layers(readout):
    readout_func_dict = {
        "mean": global_mean_pool,
        "sum": global_add_pool,
        "max": global_max_pool,
        "identity": identity,
        "cat_max_sum": cat_max_sum,
    }
    readout_func_dict = {k.lower(): v for k, v in readout_func_dict.items()}
    return readout_func_dict[readout.lower()]


class GNNPool(nn.Module):
    def __init__(self, readout):
        super().__init__()
        self.readout = get_readout_layers(readout)

    def forward(self, x, batch):
        return self.readout(x, batch)


##
# GNN models
##
class GNNBase(nn.Module):
    def __init__(self):
        super(GNNBase, self).__init__()

    def _argsparse(self, *args, **kwargs):
        r"""Parse the possible input types.
        If the x and edge_index are in args, follow the args.
        In other case, find them in kwargs.
        """
        if args:
            if len(args) == 1:
                data = args[0]
                x = data.x
                edge_index = data.edge_index
                if hasattr(data, "edge_attr"):
                    edge_attr = data.edge_attr
                else:
                    edge_attr = torch.ones(
                        (edge_index.shape[1], self.edge_dim),
                        dtype=torch.float32,
                        device=x.device,
                    )
                if hasattr(data, "batch"):
                    batch = data.batch
                else:
                    batch = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
                if hasattr(data, "edge_weight") and data.edge_weight is not None:
                    edge_weight = data.edge_weight
                else:
                    edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32, device=x.device)

            elif len(args) == 2:
                x, edge_index = args[0], args[1]
                batch = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
                edge_attr = torch.ones(
                    (edge_index.shape[1], self.edge_dim),
                    dtype=torch.float32,
                    device=x.device,
                )
                edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32, device=x.device)

            elif len(args) == 3:
                x, edge_index, edge_attr = args[0], args[1], args[2]
                batch = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
                edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32, device=x.device)

            elif len(args) == 4:
                x, edge_index, edge_attr, batch = args[0], args[1], args[2], args[3]
                edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32, device=x.device)
            else:
                raise ValueError(
                    f"forward's args should take 1, 2 or 3 arguments but got {len(args)}"
                )
        else:
            data: Batch = kwargs.get("data")
            if not data:
                x = kwargs.get("x")
                edge_index = kwargs.get("edge_index")
                adj = kwargs.get("adj")
                edge_weight = kwargs.get("edge_weight")
                if "edge_index" not in kwargs:
                    assert (
                        adj is not None
                    ), "forward's args is empty and required adj is not in kwargs"
                    if torch.is_tensor(adj):
                        edge_index, edge_weight = from_adj_to_edge_index_torch(adj)
                    else:
                        edge_index, edge_weight = from_adj_to_edge_index_torch(
                            torch.from_numpy(adj)
                        )
                if "adj" not in kwargs:
                    assert (
                        edge_index is not None
                    ), "forward's args is empty and required edge_index is not in kwargs"
                assert (
                    x is not None
                ), "forward's args is empty and required node features x is not in kwargs"
                edge_attr = kwargs.get("edge_attr")
                if "edge_attr" not in kwargs:
                    edge_attr = torch.ones(
                        (edge_index.shape[1], self.edge_dim),
                        dtype=torch.float32,
                        device=x.device,
                    )
                batch = kwargs.get("batch")
                if torch.is_tensor(batch):
                    if batch.size == 0:
                        batch = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
                else:
                    if not batch:
                        batch = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
                if "edge_weight" not in kwargs:
                    edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32, device=x.device)

            else:
                x = data.x
                edge_index = data.edge_index
                if hasattr(data, "edge_attr"):
                    edge_attr = data.edge_attr
                    if edge_attr is None:
                        edge_attr = torch.ones(
                            (edge_index.shape[1], self.edge_dim),
                            dtype=torch.float64,
                            device=x.device,
                        )
                else:
                    edge_attr = torch.ones(
                        (edge_index.shape[1], self.edge_dim),
                        dtype=torch.float32,
                        device=x.device,
                    )
                if hasattr(data, "batch"):
                    batch = data.batch
                    if batch is None:
                        batch = torch.zeros(
                            x.shape[0], dtype=torch.int64, device=x.device
                        )
                else:
                    batch = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
                if hasattr(data, "edge_weight"):
                    edge_weight = data.edge_weight
                    if edge_weight is None:
                        edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32, device=x.device)
                else:
                    edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32, device=x.device)
        return x, edge_index, edge_attr, edge_weight, batch


# Basic structure of GNNs
class GNN_basic(GNNBase):
    def __init__(
        self,
        input_dim,
        output_dim,
        model_params,
        graph_regression,
    ):
        super(GNN_basic, self).__init__()#edge_dim)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.edge_dim = model_params["edge_dim"]
        self.num_layers = model_params["num_layers"]
        self.hidden_dim = model_params["hidden_dim"]
        self.dropout = model_params["dropout"]
        # readout
        self.readout = model_params["readout"]
        self.readout_layer = GNNPool(self.readout)
        #self.default_num_nodes = model_params["default_num_nodes"]
        self.get_layers()
        self.graph_regression = graph_regression

    def get_layers(self):
        # GNN layers
        self.convs = nn.ModuleList()
        current_dim = self.input_dim
        for l in range(self.num_layers):
            self.convs.append(NNConv(current_dim, self.hidden_dim))
            current_dim = self.hidden_dim
        # FC layers
        mlp_dim = current_dim*2 if self.readout=='cat_max_sum' else current_dim
        self.mlps = nn.Sequential(
            nn.Linear(mlp_dim, mlp_dim),
            nn.ReLU(),
            nn.Linear(mlp_dim, self.output_dim))
        return

    def forward(self, *args, **kwargs):
        _, _, _, _, batch = self._argsparse(*args, **kwargs)
        # node embedding for GNN
        emb = self.get_emb(*args, **kwargs)
        x = self.readout_layer(emb, batch)
        self.logits = self.mlps(x)
        if self.graph_regression:
            return self.logits
        else:
            self.probs = F.log_softmax(self.logits, dim=-1)
            return self.probs

    def loss(self, pred, label):
        if self.graph_regression:
            return F.mse_loss(pred, label)
        else:
            return F.cross_entropy(pred, label)

    def get_emb(self, *args, **kwargs):
        x, edge_index, edge_attr, edge_weight, _ = self._argsparse(*args, **kwargs)

        for layer in self.convs:
            x = layer(x, edge_index, edge_attr*edge_weight[:, None])
            x = F.relu(x)
            x = F.dropout(x, self.dropout, training=self.training)
        return x

    def get_graph_rep(self, *args, **kwargs):
        x, edge_index, edge_attr, edge_weight, batch = self._argsparse(*args, **kwargs)
        for layer in self.convs:
            x = layer(x, edge_index, edge_attr*edge_weight[:, None])
            x = F.relu(x) # maybe replace the ReLU with LeakyReLU
            x = F.dropout(x, self.dropout, training=self.training)
        x = self.readout_layer(x, batch)
        return x

    def get_pred_label(self, pred):
        return pred.argmax(dim=1)


class PNA(GNN_basic):
    """Edge-aware PNA with training-set feature statistics and degree scalers.

    The shared graph pooling/head and forward interface match the other models.
    Regression outputs are in the training target's standardized scale; the
    experiment runner converts them back to the dataset-provided DNS scale.
    """
    def __init__(self, input_dim, output_dim, model_params, graph_regression):
        if 'degree_histogram' not in model_params:
            raise ValueError("PNA needs a training-set degree_histogram; use code/train_pna.py")
        self.degree_histogram = torch.as_tensor(model_params['degree_histogram']).cpu()
        super().__init__(input_dim, output_dim, model_params, graph_regression)
        statistics = model_params.get('feature_statistics', {})
        for prefix, size in [('node', input_dim), ('edge', self.edge_dim)]:
            for suffix, default in [('mean', torch.zeros(size)), ('std', torch.ones(size))]:
                value = torch.as_tensor(statistics.get(f'{prefix}_{suffix}', default), dtype=torch.float32)
                if suffix == 'std':
                    value = value.clamp_min(1e-8)
                self.register_buffer(f'{prefix}_{suffix}', value)

    def get_layers(self):
        self.convs = nn.ModuleList()
        current_dim = self.input_dim
        for _ in range(self.num_layers):
            self.convs.append(PNAConv(
                current_dim, self.hidden_dim,
                aggregators=['mean', 'std', 'max', 'min'],
                scalers=['identity', 'amplification', 'attenuation'],
                deg=self.degree_histogram, edge_dim=self.edge_dim, towers=1,
            ))
            current_dim = self.hidden_dim
        pooled_dim = current_dim * 2 if self.readout == 'cat_max_sum' else current_dim
        self.mlps = nn.Sequential(nn.Linear(pooled_dim, current_dim), nn.ReLU(),
                                  nn.Linear(current_dim, self.output_dim))

    def get_emb(self, *args, **kwargs):
        x, edge_index, edge_attr, edge_weight, _ = self._argsparse(*args, **kwargs)
        x = (x - self.node_mean) / self.node_std
        edge_attr = (edge_attr - self.edge_mean) / self.edge_std
        for layer in self.convs:
            x = F.relu(layer(x, edge_index, edge_attr * edge_weight[:, None]))
            x = F.dropout(x, self.dropout, training=self.training)
        return x

    def get_graph_rep(self, *args, **kwargs):
        _, _, _, _, batch = self._argsparse(*args, **kwargs)
        return self.readout_layer(self.get_emb(*args, **kwargs), batch)


class GAT(GNN_basic):
    def __init__(self, input_dim, output_dim, model_params, graph_regression):
        super().__init__(
            input_dim,
            output_dim,
            model_params,
            graph_regression,
        )

    def get_layers(self):
        self.convs = nn.ModuleList()
        current_dim = self.input_dim
        for l in range(self.num_layers):
            self.convs.append(
                GATConv(current_dim, self.hidden_dim, edge_dim=self.edge_dim)
            )
            current_dim = self.hidden_dim
        # FC layers
        mlp_dim = current_dim*2 if self.readout=='cat_max_sum' else current_dim
        self.mlps = nn.Sequential(
            nn.Linear(mlp_dim, mlp_dim),
            nn.LeakyReLU(),
            nn.Linear(mlp_dim, self.output_dim))
        return


class GCN(GNN_basic):
    def __init__(
        self,
        input_dim,
        output_dim,
        model_params,
        graph_regression,
    ):
        super().__init__(
            input_dim,
            output_dim,
            model_params,
            graph_regression,
        )

    def get_layers(self):
        self.convs = nn.ModuleList()
        current_dim = self.input_dim
        for l in range(self.num_layers):
            self.convs.append(GCNConv(current_dim, self.hidden_dim))
            current_dim = self.hidden_dim
        # FC layers
        mlp_dim = current_dim*2 if self.readout=='cat_max_sum' else current_dim
        self.mlps = nn.Linear(mlp_dim, self.output_dim)
        return
    
    def get_emb(self, *args, **kwargs):
        x, edge_index, _, _, _ = self._argsparse(*args, **kwargs)

        for layer in self.convs:
            x = layer(x, edge_index)
            nn.PReLU()
            x = F.dropout(x, self.dropout, training=self.training)
        return x


class GIN(GNN_basic):
    def __init__(
        self,
        input_dim,
        output_dim,
        model_params,
        graph_regression,
    ):
        super().__init__(
            input_dim,
            output_dim,
            model_params,
            graph_regression,
        )

    def get_layers(self):
        self.convs = nn.ModuleList()
        current_dim = self.input_dim
        for l in range(self.num_layers):
            self.convs.append(
                GINEConv(
                    nn=nn.Sequential(
                        nn.Linear(current_dim, self.hidden_dim),
                        nn.ReLU(),
                        nn.Linear(self.hidden_dim, self.hidden_dim),
                    ),
                    edge_dim=self.edge_dim,
                )
            )
            current_dim = self.hidden_dim
        # FC layers
        mlp_dim = current_dim*2 if self.readout=='cat_max_sum' else current_dim
        self.mlps = nn.Sequential(
            nn.Linear(mlp_dim, mlp_dim),
            nn.LeakyReLU(),
            nn.Linear(mlp_dim, self.output_dim))
        return


class TRANSFORMER(GNN_basic): #uppercase
    def __init__(
        self,
        input_dim,
        output_dim,
        model_params,
        graph_regression,
    ):
        super().__init__(
            input_dim,
            output_dim,
            model_params,
            graph_regression,
        )

    def get_layers(self):
        self.convs = nn.ModuleList()
        current_dim = self.input_dim
        for l in range(self.num_layers):
            self.convs.append(
                   TransformerConv(current_dim, self.hidden_dim, heads=4, edge_dim=self.edge_dim, concat=False)
                   )
            current_dim = self.hidden_dim*1

        # FC layers
        mlp_dim = current_dim*2 if self.readout=='cat_max_sum' else current_dim
        self.mlps = nn.Linear(mlp_dim, self.output_dim)
        return


class GPS(GNN_basic):
    """GPS graph transformer (Rampasek et al., 2022) built on PyG's GPSConv.

    Each layer runs a local GINE message-passing step over the line features and
    a global multi-head attention step over all buses of the same graph, then
    combines them:  X_M = GINE(X, E, A),  X_T = Attn(X),  X' = MLP(X_M + X_T).
    """

    def __init__(self, input_dim, output_dim, model_params, graph_regression):
        self.heads = model_params.get("heads") or 4
        super().__init__(
            input_dim,
            output_dim,
            model_params,
            graph_regression,
        )

    def local_conv(self):
        return GINEConv(nn=nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        ), edge_dim=self.edge_dim)

    def get_layers(self):
        if self.hidden_dim % self.heads != 0:
            raise ValueError(
                f"GPS needs hidden_dim ({self.hidden_dim}) divisible by heads ({self.heads})."
            )
        # GPSConv keeps the channel count fixed, so project node features first
        self.node_encoder = nn.Linear(self.input_dim, self.hidden_dim)
        self.convs = nn.ModuleList()
        for l in range(self.num_layers):
            local_mp = self.local_conv()
            self.convs.append(
                GPSConv(
                    self.hidden_dim,
                    local_mp,
                    heads=self.heads,
                    dropout=self.dropout,
                    attn_kwargs={"dropout": self.dropout},
                )
            )
        # FC layers
        mlp_dim = self.hidden_dim*2 if self.readout=='cat_max_sum' else self.hidden_dim
        self.mlps = nn.Sequential(
            nn.Linear(mlp_dim, mlp_dim),
            nn.LeakyReLU(),
            nn.Linear(mlp_dim, self.output_dim))
        return

    def get_emb(self, *args, **kwargs):
        x, edge_index, edge_attr, edge_weight, batch = self._argsparse(*args, **kwargs)
        x = self.node_encoder(x)
        edge_attr = edge_attr.float() * edge_weight[:, None]
        for layer in self.convs:
            # GPSConv applies its own residuals, norms, dropout and MLP;
            # `batch` keeps the global attention within each graph
            x = layer(x, edge_index, batch, edge_attr=edge_attr)
        return x

    def get_graph_rep(self, *args, **kwargs):
        _, _, _, _, batch = self._argsparse(*args, **kwargs)
        return self.readout_layer(self.get_emb(*args, **kwargs), batch)

class PNA_GPS(GPS):
    """GPS blocks with PNA local messages and optional peak standardized flow at readout."""
    def __init__(self, input_dim, output_dim, model_params, graph_regression):
        if 'degree_histogram' not in model_params:
            raise ValueError("PNA-GPS requires a source-training degree histogram")
        self.degree_histogram = torch.as_tensor(model_params['degree_histogram']).cpu()
        self.use_peak = model_params.get('peak_flow', False)
        super().__init__(input_dim, output_dim, model_params, graph_regression)
        if self.use_peak:
            first = self.mlps[0]
            self.mlps[0] = nn.Linear(first.in_features + 1, first.out_features)

    def local_conv(self):
        return PNAConv(self.hidden_dim, self.hidden_dim, edge_dim=self.edge_dim,
                       aggregators=['mean', 'std', 'max', 'min'],
                       scalers=['identity', 'amplification', 'attenuation'],
                       deg=self.degree_histogram)

    def forward(self, *args, **kwargs):
        pooled = self.get_graph_rep(*args, **kwargs)
        if self.use_peak:
            data = args[0] if len(args) == 1 else kwargs.get('data')
            peak = getattr(data, 'peak_flow', None)
            if peak is None:
                raise ValueError("Supply peak_flow computed from standardized flow features")
            pooled = torch.cat([pooled, peak.reshape(-1, 1)], dim=1)
        self.logits = self.mlps(pooled)
        return self.logits if self.graph_regression else F.log_softmax(self.logits, dim=-1)
