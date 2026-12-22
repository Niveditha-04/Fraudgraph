"""
Trains and scores one XGBoost model in its own process.

Run directly, never imported: loading xgboost in the same process as
torch_geometric segfaults on this machine (two bundled OpenMP runtimes
collide). This worker never imports torch, so the parent process can keep
xgboost out of its own memory space entirely by shelling out here instead.
"""
import sys

import numpy as np
from xgboost import XGBClassifier


def main():
    in_path, out_path, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    arrs = np.load(in_path)
    x_train, y_train = arrs["x_train"], arrs["y_train"]
    x_val, x_test = arrs["x_val"], arrs["x_test"]

    n_pos, n_neg = int((y_train == 1).sum()), int((y_train == 0).sum())
    clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=n_neg / n_pos,
        random_state=seed,
        eval_metric="aucpr",
        n_jobs=-1,
    )
    clf.fit(x_train, y_train)
    illicit_col = list(clf.classes_).index(1)
    val_probs = clf.predict_proba(x_val)[:, illicit_col]
    test_probs = clf.predict_proba(x_test)[:, illicit_col]
    np.savez(out_path, val_probs=val_probs, test_probs=test_probs)


if __name__ == "__main__":
    main()
