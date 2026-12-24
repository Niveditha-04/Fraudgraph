"""
Random Forest on the 93 local features only (Elliptic columns 0-92), with
the 72 aggregated one-hop neighbor features (columns 93-164) dropped. Same
temporal split, same 5 seeds and same RandomForestClassifier hyperparameters
as models/run_full_baseline_comparison.py's full-feature Random Forest,
which scored 0.671 +/- 0.002 AUC-PR on Elliptic test. This isolates how much
of that score comes from the aggregated columns already summarizing each
transaction's neighborhood, versus the graph models' own message passing.
"""
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from models.data_utils import prepare_data
from models.metrics import compute_metrics

SEEDS = [0, 1, 2, 3, 4]
N_LOCAL = 93
RESULTS_PATH = "experiments/results/rf_local_only.json"


def main():
    pdata = prepare_data()
    x = pdata.x.numpy()[:, :N_LOCAL]
    y = pdata.y.numpy()

    x_train, y_train = x[pdata.train_mask.numpy()], y[pdata.train_mask.numpy()]
    x_test, y_test = x[pdata.test_mask.numpy()], y[pdata.test_mask.numpy()]

    print(f"local-only feature matrix: {x.shape[1]} columns (dropped {pdata.x.shape[1] - N_LOCAL} aggregated)")

    auc_prs = []
    for seed in SEEDS:
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)
        clf.fit(x_train, y_train)
        illicit_col = list(clf.classes_).index(1)
        test_probs = clf.predict_proba(x_test)[:, illicit_col]
        m = compute_metrics(y_test, test_probs)
        auc_prs.append(m.auc_pr)
        print(f"  seed {seed}: auc_pr={m.auc_pr:.4f}  precision={m.precision:.4f}  recall={m.recall:.4f}")

    mean_auc_pr = float(np.mean(auc_prs))
    std_auc_pr = float(np.std(auc_prs))
    print(f"\nRandom Forest, 93 local features only: {mean_auc_pr:.4f} +/- {std_auc_pr:.4f} AUC-PR (5 seeds)")
    print(f"Random Forest, all 165 features (from README): 0.671 +/- 0.002 AUC-PR")

    result = {
        "seeds": SEEDS,
        "n_features": N_LOCAL,
        "auc_pr_per_seed": auc_prs,
        "auc_pr_mean": mean_auc_pr,
        "auc_pr_std": std_auc_pr,
        "full_feature_auc_pr_mean": 0.671,
        "full_feature_auc_pr_std": 0.002,
        "full_feature_n_features": 165,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nsaved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
