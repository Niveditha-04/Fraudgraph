"""
Shared training and evaluation harness for GraphSAGE and GAT.

Full-batch training (whole graph each step): 203,769 nodes with up to 128
hidden dims fit comfortably in memory, so neighbor sampling is not needed at
this scale. Early stopping is on validation AUC-PR (not val loss, not
accuracy), since AUC-PR on the illicit class is the metric that matters here.
"""
import copy
import time

import torch
import torch.nn.functional as F

from models.data_utils import PreparedData
from models.metrics import Metrics, compute_metrics


def train_gnn(
    model: torch.nn.Module,
    pdata: PreparedData,
    epochs: int = 300,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    patience: int = 30,
    device: str = "cpu",
    verbose: bool = True,
) -> tuple[Metrics, Metrics, dict, dict]:
    model = model.to(device)
    x = pdata.x.to(device)
    edge_index = pdata.edge_index_undirected.to(device)
    y = pdata.y.to(device)
    train_mask = pdata.train_mask.to(device)
    val_mask = pdata.val_mask.to(device)
    test_mask = pdata.test_mask.to(device)
    class_weights = pdata.class_weights.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_auc_pr = -1.0
    best_state = None
    best_epoch = -1
    epochs_since_improve = 0
    history = {"train_loss": [], "val_auc_pr": []}

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(x, edge_index)
        loss = F.cross_entropy(out[train_mask], y[train_mask], weight=class_weights)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out = model(x, edge_index)
            val_probs = F.softmax(out[val_mask], dim=1)[:, 1].cpu().numpy()
            val_y = y[val_mask].cpu().numpy()
            val_metrics = compute_metrics(val_y, val_probs)

        history["train_loss"].append(loss.item())
        history["val_auc_pr"].append(val_metrics.auc_pr)

        if val_metrics.auc_pr > best_val_auc_pr:
            best_val_auc_pr = val_metrics.auc_pr
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1

        if verbose and (epoch % 20 == 0 or epoch == 1):
            print(
                f"  epoch {epoch:4d}  train_loss={loss.item():.4f}  "
                f"val_auc_pr={val_metrics.auc_pr:.4f}  (best={best_val_auc_pr:.4f} @ {best_epoch})"
            )

        if epochs_since_improve >= patience:
            if verbose:
                print(f"  early stopping at epoch {epoch} (no val improvement for {patience} epochs)")
            break

    elapsed = time.time() - t0
    if verbose:
        print(f"  training took {elapsed:.1f}s, best epoch {best_epoch}, best val AUC-PR {best_val_auc_pr:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index)
        val_probs = F.softmax(out[val_mask], dim=1)[:, 1].cpu().numpy()
        test_probs = F.softmax(out[test_mask], dim=1)[:, 1].cpu().numpy()

    val_y_np = y[val_mask].cpu().numpy()
    test_y_np = y[test_mask].cpu().numpy()
    val_metrics = compute_metrics(val_y_np, val_probs)
    test_metrics = compute_metrics(test_y_np, test_probs)

    raw = {"val_probs": val_probs, "val_y": val_y_np, "test_probs": test_probs, "test_y": test_y_np}
    return val_metrics, test_metrics, history, raw


def train_gnn_split(
    model: torch.nn.Module,
    npdata,
    epochs: int = 25,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    patience: int = 6,
    device: str = "cpu",
    verbose: bool = True,
) -> tuple[Metrics, Metrics, dict]:
    """
    Same loop as train_gnn, but for data prepared with
    prepare_pp_data_no_leakage: each split is forwarded through its own
    subgraph, so no split's embeddings see another split's edges or nodes.
    """
    model = model.to(device)
    train_x, train_edge, train_y = npdata.train.x.to(device), npdata.train.edge_index.to(device), npdata.train.y.to(device)
    val_x, val_edge, val_y = npdata.val.x.to(device), npdata.val.edge_index.to(device), npdata.val.y.to(device)
    test_x, test_edge, test_y = npdata.test.x.to(device), npdata.test.edge_index.to(device), npdata.test.y.to(device)
    train_labeled = npdata.train.labeled_mask.to(device)
    val_labeled = npdata.val.labeled_mask.to(device)
    test_labeled = npdata.test.labeled_mask.to(device)
    class_weights = npdata.class_weights.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_auc_pr = -1.0
    best_state = None
    best_epoch = -1
    epochs_since_improve = 0
    history = {"train_loss": [], "val_auc_pr": []}

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(train_x, train_edge)
        loss = F.cross_entropy(out[train_labeled], train_y[train_labeled], weight=class_weights)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = model(val_x, val_edge)
            val_probs = F.softmax(val_out[val_labeled], dim=1)[:, 1].cpu().numpy()
            val_y_np = val_y[val_labeled].cpu().numpy()
            val_metrics = compute_metrics(val_y_np, val_probs)

        history["train_loss"].append(loss.item())
        history["val_auc_pr"].append(val_metrics.auc_pr)

        if val_metrics.auc_pr > best_val_auc_pr:
            best_val_auc_pr = val_metrics.auc_pr
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1

        if verbose and (epoch % 20 == 0 or epoch == 1):
            print(
                f"  epoch {epoch:4d}  train_loss={loss.item():.4f}  "
                f"val_auc_pr={val_metrics.auc_pr:.4f}  (best={best_val_auc_pr:.4f} @ {best_epoch})"
            )

        if epochs_since_improve >= patience:
            if verbose:
                print(f"  early stopping at epoch {epoch} (no val improvement for {patience} epochs)")
            break

    elapsed = time.time() - t0
    if verbose:
        print(f"  training took {elapsed:.1f}s, best epoch {best_epoch}, best val AUC-PR {best_val_auc_pr:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_out = model(val_x, val_edge)
        test_out = model(test_x, test_edge)
        val_probs = F.softmax(val_out[val_labeled], dim=1)[:, 1].cpu().numpy()
        test_probs = F.softmax(test_out[test_labeled], dim=1)[:, 1].cpu().numpy()

    val_y_np = val_y[val_labeled].cpu().numpy()
    test_y_np = test_y[test_labeled].cpu().numpy()
    val_metrics = compute_metrics(val_y_np, val_probs)
    test_metrics = compute_metrics(test_y_np, test_probs)

    raw = {"val_probs": val_probs, "val_y": val_y_np, "test_probs": test_probs, "test_y": test_y_np}
    return val_metrics, test_metrics, history, raw
