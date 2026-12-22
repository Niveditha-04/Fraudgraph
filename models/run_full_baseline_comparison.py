"""
5-seed comparison of Random Forest, XGBoost, Logistic Regression, GraphSAGE
and GAT on both Elliptic and Elliptic++, tuned on validation only.

For every model: AUC-PR, plus precision and recall at the default 0.5
threshold and at a validation-tuned threshold (the F1-maximizing threshold
on the validation set, same convention as models/threshold_analysis.py).
Reports mean +/- std across 5 seeds.

Elliptic++'s GraphSAGE and GAT use the split-isolated subgraphs from
models/run_elliptic_pp_no_leakage.py (see models/check_elliptic_pp_leakage.py
for why): base Elliptic has zero cross-split edges already (verified), so
its GNNs use the regular single-graph setup unchanged.

Random Forest, XGBoost and Logistic Regression never see edges, so the
split-subgraph construction does not apply to them on either dataset; they
use the plain train/val/test node masks.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from models.data_utils import PreparedData, prepare_data
from models.data_utils_pp import prepare_pp_data, prepare_pp_data_no_leakage
from models.gnn_models import GAT, GraphSAGE
from models.threshold_analysis import best_f1_threshold, evaluate_at_threshold
from models.train_gnn import train_gnn, train_gnn_split

SEEDS = [0, 1, 2, 3, 4]

ELLIPTIC_GNN_EPOCHS, ELLIPTIC_GNN_PATIENCE = 300, 30
PP_GNN_HIDDEN, PP_GNN_EPOCHS, PP_GNN_PATIENCE = 16, 25, 6

RESULTS_PATH = "models/results/full_baseline_comparison.json"


def _tree_scores(clf, pdata: PreparedData):
    x = pdata.x.numpy()
    y = pdata.y.numpy()
    x_train, y_train = x[pdata.train_mask.numpy()], y[pdata.train_mask.numpy()]
    x_val, y_val = x[pdata.val_mask.numpy()], y[pdata.val_mask.numpy()]
    x_test, y_test = x[pdata.test_mask.numpy()], y[pdata.test_mask.numpy()]

    clf.fit(x_train, y_train)
    illicit_col = list(clf.classes_).index(1)
    val_probs = clf.predict_proba(x_val)[:, illicit_col]
    test_probs = clf.predict_proba(x_test)[:, illicit_col]
    return y_val, val_probs, y_test, test_probs


def run_rf(pdata: PreparedData, seed: int):
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)
    return _tree_scores(clf, pdata)


def run_xgb(pdata: PreparedData, seed: int):
    # xgboost segfaults when imported in the same process as torch_geometric
    # on this machine (two bundled OpenMP runtimes collide) -- trained in a
    # separate process instead. See models/_xgb_subprocess_worker.py.
    x = pdata.x.numpy()
    y = pdata.y.numpy()
    x_train, y_train = x[pdata.train_mask.numpy()], y[pdata.train_mask.numpy()]
    x_val, y_val = x[pdata.val_mask.numpy()], y[pdata.val_mask.numpy()]
    x_test, y_test = x[pdata.test_mask.numpy()], y[pdata.test_mask.numpy()]

    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, "in.npz")
        out_path = os.path.join(tmp, "out.npz")
        np.savez(in_path, x_train=x_train, y_train=y_train, x_val=x_val, x_test=x_test)
        subprocess.run(
            [sys.executable, "-m", "models._xgb_subprocess_worker", in_path, out_path, str(seed)],
            check=True,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        )
        out = np.load(out_path)
        val_probs, test_probs = out["val_probs"], out["test_probs"]

    return y_val, val_probs, y_test, test_probs


def run_lr(pdata: PreparedData, seed: int):
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    return _tree_scores(clf, pdata)


def run_graphsage_elliptic(pdata: PreparedData, seed: int):
    torch.manual_seed(seed)
    model = GraphSAGE(pdata.x.shape[1])
    _, _, _, raw = train_gnn(model, pdata, epochs=ELLIPTIC_GNN_EPOCHS, patience=ELLIPTIC_GNN_PATIENCE, verbose=False)
    return raw["val_y"], raw["val_probs"], raw["test_y"], raw["test_probs"]


def run_gat_elliptic(pdata: PreparedData, seed: int):
    torch.manual_seed(seed)
    model = GAT(pdata.x.shape[1], heads=8)
    _, _, _, raw = train_gnn(model, pdata, epochs=ELLIPTIC_GNN_EPOCHS, patience=ELLIPTIC_GNN_PATIENCE, verbose=False)
    return raw["val_y"], raw["val_probs"], raw["test_y"], raw["test_probs"]


def run_graphsage_pp(npdata, seed: int):
    torch.manual_seed(seed)
    model = GraphSAGE(npdata.train.x.shape[1], hidden_dim=PP_GNN_HIDDEN)
    _, _, _, raw = train_gnn_split(model, npdata, epochs=PP_GNN_EPOCHS, patience=PP_GNN_PATIENCE, verbose=False)
    return raw["val_y"], raw["val_probs"], raw["test_y"], raw["test_probs"]


def run_gat_pp(npdata, seed: int):
    torch.manual_seed(seed)
    model = GAT(npdata.train.x.shape[1], hidden_dim=PP_GNN_HIDDEN, heads=4)
    _, _, _, raw = train_gnn_split(model, npdata, epochs=PP_GNN_EPOCHS, patience=PP_GNN_PATIENCE, verbose=False)
    return raw["val_y"], raw["val_probs"], raw["test_y"], raw["test_probs"]


def summarize(name: str, per_seed: list[dict]) -> dict:
    def mean_std(key):
        vals = [r[key] for r in per_seed]
        return float(np.mean(vals)), float(np.std(vals))

    out = {"model": name, "n_seeds": len(per_seed)}
    for key in ["auc_pr", "precision_at_0.5", "recall_at_0.5", "precision_at_tuned", "recall_at_tuned"]:
        m, s = mean_std(key)
        out[key] = {"mean": m, "std": s}
    out["tuned_threshold"] = {"mean": float(np.mean([r["tuned_threshold"] for r in per_seed]))}
    return out


def evaluate_one_seed(y_val, val_probs, y_test, test_probs) -> dict:
    from models.metrics import compute_metrics

    auc_pr = compute_metrics(y_test, test_probs).auc_pr
    at_default = evaluate_at_threshold(y_test, test_probs, 0.5)
    threshold = best_f1_threshold(y_val, val_probs)
    at_tuned = evaluate_at_threshold(y_test, test_probs, threshold)
    return {
        "auc_pr": auc_pr,
        "precision_at_0.5": at_default["precision"],
        "recall_at_0.5": at_default["recall"],
        "tuned_threshold": threshold,
        "precision_at_tuned": at_tuned["precision"],
        "recall_at_tuned": at_tuned["recall"],
    }


def run_dataset(dataset_name: str, model_fns: dict) -> dict:
    print(f"\n{'#' * 70}\n# {dataset_name}\n{'#' * 70}")
    results = {}
    for model_name, fn in model_fns.items():
        print(f"\n--- {model_name} ({len(SEEDS)} seeds) ---")
        per_seed = []
        t0 = time.time()
        for seed in SEEDS:
            y_val, val_probs, y_test, test_probs = fn(seed)
            r = evaluate_one_seed(y_val, val_probs, y_test, test_probs)
            per_seed.append(r)
            print(f"  seed {seed}: auc_pr={r['auc_pr']:.4f}  "
                  f"p@0.5={r['precision_at_0.5']:.4f} r@0.5={r['recall_at_0.5']:.4f}  "
                  f"p@tuned={r['precision_at_tuned']:.4f} r@tuned={r['recall_at_tuned']:.4f} (t={r['tuned_threshold']:.2f})")
        elapsed = time.time() - t0
        summary = summarize(model_name, per_seed)
        summary["elapsed_s"] = elapsed
        results[model_name] = summary
        print(f"  {model_name}: auc_pr={summary['auc_pr']['mean']:.4f}+/-{summary['auc_pr']['std']:.4f}  "
              f"({elapsed:.1f}s for {len(SEEDS)} seeds)")
    return results


def print_table(dataset_name: str, results: dict):
    print(f"\n{dataset_name} -- mean +/- std across {len(SEEDS)} seeds")
    header = f"{'model':<20} {'auc_pr':>16} {'prec@0.5':>16} {'rec@0.5':>16} {'prec@tuned':>16} {'rec@tuned':>16}"
    print(header)
    for name, r in results.items():
        def fmt(key):
            return f"{r[key]['mean']:.3f}+/-{r[key]['std']:.3f}"
        print(f"{name:<20} {fmt('auc_pr'):>16} {fmt('precision_at_0.5'):>16} {fmt('recall_at_0.5'):>16} "
              f"{fmt('precision_at_tuned'):>16} {fmt('recall_at_tuned'):>16}")


def main():
    elliptic_pdata = prepare_data()
    elliptic_models = {
        "Random Forest": lambda seed: run_rf(elliptic_pdata, seed),
        "XGBoost": lambda seed: run_xgb(elliptic_pdata, seed),
        "Logistic Regression": lambda seed: run_lr(elliptic_pdata, seed),
        "GraphSAGE": lambda seed: run_graphsage_elliptic(elliptic_pdata, seed),
        "GAT": lambda seed: run_gat_elliptic(elliptic_pdata, seed),
    }
    elliptic_results = run_dataset("Elliptic", elliptic_models)

    pp_pdata = prepare_pp_data()
    pp_npdata = prepare_pp_data_no_leakage()
    pp_models = {
        "Random Forest": lambda seed: run_rf(pp_pdata, seed),
        "XGBoost": lambda seed: run_xgb(pp_pdata, seed),
        "Logistic Regression": lambda seed: run_lr(pp_pdata, seed),
        "GraphSAGE": lambda seed: run_graphsage_pp(pp_npdata, seed),
        "GAT": lambda seed: run_gat_pp(pp_npdata, seed),
    }
    pp_results = run_dataset("Elliptic++", pp_models)

    print("\n" + "=" * 70)
    print("Summary tables")
    print("=" * 70)
    print_table("Elliptic", elliptic_results)
    print_table("Elliptic++", pp_results)

    all_results = {
        "seeds": SEEDS,
        "elliptic": elliptic_results,
        "elliptic_pp": pp_results,
        "note": "Elliptic++ GraphSAGE/GAT use split-isolated subgraphs (no cross-split edges); "
                "base Elliptic has zero cross-split edges already, verified in "
                "models/check_elliptic_pp_leakage.py's base-Elliptic counterpart check.",
    }
    os.makedirs("models/results", exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nsaved results to {RESULTS_PATH}")
    return all_results


if __name__ == "__main__":
    main()
