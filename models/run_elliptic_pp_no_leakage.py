"""
Reruns GraphSAGE and GAT on the Elliptic++ wallet graph with no cross-split
edges (models/check_elliptic_pp_leakage.py found 193,829 edges connecting
wallets from different splits in the original run_elliptic_pp.py setup).
Each split here is its own subgraph: only nodes and edges from its own time
range. The baseline does not use edges, so it is unaffected and not rerun;
its old number is reused for the side-by-side table.

Same seed, hidden_dim and epoch budget as run_elliptic_pp.py, so the two
runs differ only in whether edges can cross a split boundary.
"""
import json
import os

import torch

from models.data_utils_pp import prepare_pp_data_no_leakage
from models.gnn_models import GAT, GraphSAGE
from models.metrics import Metrics
from models.train_gnn import train_gnn_split

WALLET_GRAPH_HIDDEN_DIM = 16
WALLET_GRAPH_EPOCHS = 25
WALLET_GRAPH_PATIENCE = 6

SEED = 42

OLD_RESULTS_PATH = "models/results/elliptic_pp_results.json"
NEW_RESULTS_PATH = "models/results/elliptic_pp_no_leakage_results.json"


def metrics_to_dict(m: Metrics) -> dict:
    return {"precision": m.precision, "recall": m.recall, "auc_pr": m.auc_pr, "n_pos": m.n_pos, "n_total": m.n_total}


def main():
    torch.manual_seed(SEED)

    npdata = prepare_pp_data_no_leakage()
    in_dim = npdata.train.x.shape[1]
    print(
        f"\nsplit subgraphs -- train: {npdata.train.x.shape[0]} nodes / {npdata.train.edge_index.shape[1]} edges, "
        f"val: {npdata.val.x.shape[0]} nodes / {npdata.val.edge_index.shape[1]} edges, "
        f"test: {npdata.test.x.shape[0]} nodes / {npdata.test.edge_index.shape[1]} edges"
    )

    print("\n" + "=" * 70)
    print("1/2 -- GraphSAGE (weighted cross-entropy, no cross-split edges)")
    print("=" * 70)
    torch.manual_seed(SEED)
    sage = GraphSAGE(in_dim, hidden_dim=WALLET_GRAPH_HIDDEN_DIM)
    sage_val, sage_test, sage_hist, _ = train_gnn_split(
        sage, npdata, epochs=WALLET_GRAPH_EPOCHS, patience=WALLET_GRAPH_PATIENCE
    )
    print(f"GraphSAGE (val):  {sage_val}")
    print(f"GraphSAGE (test): {sage_test}")

    print("\n" + "=" * 70)
    print("2/2 -- GAT (weighted cross-entropy, no cross-split edges)")
    print("=" * 70)
    torch.manual_seed(SEED)
    gat = GAT(in_dim, hidden_dim=WALLET_GRAPH_HIDDEN_DIM, heads=4)
    gat_val, gat_test, gat_hist, _ = train_gnn_split(
        gat, npdata, epochs=WALLET_GRAPH_EPOCHS, patience=WALLET_GRAPH_PATIENCE
    )
    print(f"GAT (val):  {gat_val}")
    print(f"GAT (test): {gat_test}")

    with open(OLD_RESULTS_PATH) as f:
        old = json.load(f)

    print("\n" + "=" * 70)
    print("Old (cross-split edges allowed) vs new (split-isolated subgraphs), test split")
    print("=" * 70)
    print(f"{'model':<14} {'precision old':>14} {'precision new':>14} {'recall old':>12} {'recall new':>12} {'auc_pr old':>12} {'auc_pr new':>12}")
    rows = [
        ("GraphSAGE", old["graphsage"]["test"], metrics_to_dict(sage_test)),
        ("GAT", old["gat"]["test"], metrics_to_dict(gat_test)),
    ]
    for name, o, n in rows:
        print(
            f"{name:<14} {o['precision']:>14.4f} {n['precision']:>14.4f} "
            f"{o['recall']:>12.4f} {n['recall']:>12.4f} {o['auc_pr']:>12.4f} {n['auc_pr']:>12.4f}"
        )
    print(f"baseline (LR, unaffected -- no edges used): auc_pr={old['baseline']['auc_pr']:.4f}")

    results = {
        "seed": SEED,
        "dataset": "elliptic_pp_wallet_graph_no_leakage",
        "note": "each split is its own subgraph; no edge connects wallets from different splits",
        "graphsage": {"val": metrics_to_dict(sage_val), "test": metrics_to_dict(sage_test)},
        "gat": {"val": metrics_to_dict(gat_val), "test": metrics_to_dict(gat_test)},
        "old_results_compared_against": OLD_RESULTS_PATH,
    }
    os.makedirs("models/results", exist_ok=True)
    with open(NEW_RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved results to {NEW_RESULTS_PATH}")

    return results


if __name__ == "__main__":
    main()
