"""Per-test-time-step AUC-PR for the baseline, GraphSAGE and GAT.

models/run_elliptic.py (seed 42) reports a single AUC-PR for the whole
t=40-49 test split: 0.2198 (Logistic Regression), 0.5424 (GraphSAGE),
0.3716 (GAT). This script runs the identical training procedure (same
seeding, same data_utils.prepare_data(), same train_baseline/train_gnn
calls) and additionally groups each model's test predictions by the time
step (40 to 49) each test node belongs to, reporting AUC-PR within each
step. Step 43 is marked separately because it is referenced elsewhere.
"""
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from data.validate_dataset import validate
from models.data_utils import prepare_data
from models.gnn_models import GAT, GraphSAGE
from models.train_gnn import train_gnn

SEED = 42
MARK_STEP = 43


def per_step_auc_pr(y_true: np.ndarray, y_score: np.ndarray, steps: np.ndarray) -> dict:
    out = {}
    for t in sorted(np.unique(steps).tolist()):
        m = steps == t
        y_t, s_t = y_true[m], y_score[m]
        n_pos = int(y_t.sum())
        if n_pos == 0 or n_pos == len(y_t):
            out[int(t)] = {"auc_pr": None, "n_pos": n_pos, "n_total": int(len(y_t)),
                           "note": "undefined, all one class in this step"}
        else:
            out[int(t)] = {"auc_pr": float(average_precision_score(y_t, s_t)),
                           "n_pos": n_pos, "n_total": int(len(y_t))}
    return out


def main():
    torch.manual_seed(SEED)

    raw_data = validate()
    time_step = raw_data.time_step

    pdata = prepare_data()
    in_dim = pdata.x.shape[1]
    test_mask_np = pdata.test_mask.numpy()
    test_steps = time_step[pdata.test_mask].numpy()
    test_y = pdata.y[pdata.test_mask].numpy()
    assert test_steps.min() == 40 and test_steps.max() == 49

    print("logistic regression baseline")
    x = pdata.x.numpy()
    y = pdata.y.numpy()
    x_train, y_train = x[pdata.train_mask.numpy()], y[pdata.train_mask.numpy()]
    x_test = x[test_mask_np]
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
    clf.fit(x_train, y_train)
    illicit_col = list(clf.classes_).index(1)
    baseline_scores = clf.predict_proba(x_test)[:, illicit_col]
    baseline_overall = float(average_precision_score(test_y, baseline_scores))
    print(f"  overall test AUC-PR: {baseline_overall:.4f} (repo's stored value: 0.2198)")

    print("\nGraphSAGE")
    torch.manual_seed(SEED)
    sage = GraphSAGE(in_dim)
    _, sage_test_metrics, _, sage_raw = train_gnn(sage, pdata, epochs=300, patience=30, verbose=False)
    print(f"  overall test AUC-PR: {sage_test_metrics.auc_pr:.4f} (repo's stored value: 0.5424)")

    print("\nGAT")
    torch.manual_seed(SEED)
    gat = GAT(in_dim)
    _, gat_test_metrics, _, gat_raw = train_gnn(gat, pdata, epochs=300, patience=30, verbose=False)
    print(f"  overall test AUC-PR: {gat_test_metrics.auc_pr:.4f} (repo's stored value: 0.3716)")

    results = {
        "seed": SEED,
        "marked_step": MARK_STEP,
        "overall": {
            "logistic_regression": baseline_overall,
            "graphsage": sage_test_metrics.auc_pr,
            "gat": gat_test_metrics.auc_pr,
        },
        "per_time_step": {
            "logistic_regression": per_step_auc_pr(test_y, baseline_scores, test_steps),
            "graphsage": per_step_auc_pr(sage_raw["test_y"], sage_raw["test_probs"], test_steps),
            "gat": per_step_auc_pr(gat_raw["test_y"], gat_raw["test_probs"], test_steps),
        },
    }

    os.makedirs("experiments/results", exist_ok=True)
    out_path = "experiments/results/per_timestep_auc_pr.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved {out_path}")

    print(f"\n{'step':>6} {'lr':>10} {'graphsage':>10} {'gat':>10}   n_pos/n_total")
    for t in range(40, 50):
        lr_row = results["per_time_step"]["logistic_regression"][t]
        sage_row = results["per_time_step"]["graphsage"][t]
        gat_row = results["per_time_step"]["gat"][t]
        marker = "  <-- marked" if t == MARK_STEP else ""
        lr_s = f"{lr_row['auc_pr']:.4f}" if lr_row["auc_pr"] is not None else "n/a"
        sage_s = f"{sage_row['auc_pr']:.4f}" if sage_row["auc_pr"] is not None else "n/a"
        gat_s = f"{gat_row['auc_pr']:.4f}" if gat_row["auc_pr"] is not None else "n/a"
        print(f"{t:>6} {lr_s:>10} {sage_s:>10} {gat_s:>10}   {sage_row['n_pos']}/{sage_row['n_total']}{marker}")


if __name__ == "__main__":
    main()
