"""
Data preparation for the Elliptic++ wallet-address graph. Mirrors
models/data_utils.py (train-only scaler fit, undirected edges for the GNNs,
train-only class weights) so the two datasets are compared under the same
preprocessing.
"""
from dataclasses import dataclass

import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.utils import to_undirected

from data.prepare_elliptic_pp import validate_and_cache
from models.data_utils import PreparedData


def prepare_pp_data() -> PreparedData:
    data = validate_and_cache()

    x_raw = data.x.clone()
    scaler = StandardScaler()
    scaler.fit(x_raw[data.train_mask].numpy())
    x = torch.from_numpy(scaler.transform(x_raw.numpy())).float()

    edge_index_undirected = to_undirected(data.edge_index)

    y_train = data.y[data.train_mask]
    n_train = y_train.numel()
    n_train_licit = int((y_train == 0).sum())
    n_train_illicit = int((y_train == 1).sum())
    w_licit = n_train / (2 * n_train_licit)
    w_illicit = n_train / (2 * n_train_illicit)
    class_weights = torch.tensor([w_licit, w_illicit], dtype=torch.float)

    print(
        f"train class weights -> licit: {w_licit:.3f}, illicit: {w_illicit:.3f} "
        f"(train set: {n_train_licit} licit / {n_train_illicit} illicit, "
        f"{n_train_illicit / n_train:.2%} illicit)"
    )

    return PreparedData(
        x=x,
        x_raw=x_raw,
        y=data.y,
        edge_index_directed=data.edge_index,
        edge_index_undirected=edge_index_undirected,
        train_mask=data.train_mask,
        val_mask=data.val_mask,
        test_mask=data.test_mask,
        class_weights=class_weights,
    )


@dataclass
class SplitSubgraph:
    x: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor
    labeled_mask: torch.Tensor  # y != 2, local to this subgraph


@dataclass
class NoLeakagePreparedData:
    train: SplitSubgraph
    val: SplitSubgraph
    test: SplitSubgraph
    class_weights: torch.Tensor


def _build_split_subgraph(x: torch.Tensor, y: torch.Tensor, edge_index: torch.Tensor,
                           time_step: torch.Tensor, lo: int, hi: int) -> SplitSubgraph:
    node_mask = (time_step >= lo) & (time_step <= hi)
    node_idx = node_mask.nonzero(as_tuple=True)[0]
    remap = torch.full((x.shape[0],), -1, dtype=torch.long)
    remap[node_idx] = torch.arange(node_idx.shape[0])

    src, dst = edge_index
    edge_in_split = node_mask[src] & node_mask[dst]
    new_edge_index = torch.stack([remap[src[edge_in_split]], remap[dst[edge_in_split]]], dim=0)

    return SplitSubgraph(x=x[node_idx], y=y[node_idx], edge_index=new_edge_index, labeled_mask=y[node_idx] != 2)


def prepare_pp_data_no_leakage() -> NoLeakagePreparedData:
    """
    Same preprocessing as prepare_pp_data (train-only scaler, undirected
    edges, train-only class weights), but each split is its own subgraph:
    only nodes whose time_step falls in that split's own range, and only
    edges where both endpoints are in that range. No edge connects wallets
    from different splits, so a split's embeddings never aggregate a
    neighbor's features from outside its own time range.
    """
    data = validate_and_cache()

    x_raw = data.x.clone()
    scaler = StandardScaler()
    scaler.fit(x_raw[data.train_mask].numpy())
    x = torch.from_numpy(scaler.transform(x_raw.numpy())).float()

    edge_index_undirected = to_undirected(data.edge_index)

    train_sub = _build_split_subgraph(x, data.y, edge_index_undirected, data.time_step, 1, 34)
    val_sub = _build_split_subgraph(x, data.y, edge_index_undirected, data.time_step, 35, 39)
    test_sub = _build_split_subgraph(x, data.y, edge_index_undirected, data.time_step, 40, 49)

    y_train = train_sub.y[train_sub.labeled_mask]
    n_train = y_train.numel()
    n_train_licit = int((y_train == 0).sum())
    n_train_illicit = int((y_train == 1).sum())
    w_licit = n_train / (2 * n_train_licit)
    w_illicit = n_train / (2 * n_train_illicit)
    class_weights = torch.tensor([w_licit, w_illicit], dtype=torch.float)

    return NoLeakagePreparedData(train=train_sub, val=val_sub, test=test_sub, class_weights=class_weights)
