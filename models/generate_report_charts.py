"""
Generates the chart images embedded in README.md from the committed result
files (models/results/full_baseline_comparison.json and
agent/results/investigation_results.json).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "assets"


def plot_model_comparison():
    with open("models/results/full_baseline_comparison.json") as f:
        r = json.load(f)
    elliptic = r["elliptic"]

    models = ["Logistic Regression", "Random Forest", "XGBoost", "GraphSAGE", "GAT"]
    labels = ["Logistic regression", "Random Forest", "XGBoost", "GraphSAGE", "GAT"]
    metrics = ["precision_at_0.5", "recall_at_0.5", "auc_pr"]
    metric_labels = ["Precision", "Recall", "AUC-PR"]
    colors = ["#4c78a8", "#f58518", "#72b7b2", "#e45756", "#54a24b"]

    x = range(len(metrics))
    width = 0.16
    fig, ax = plt.subplots(figsize=(9, 5.5))
    n = len(models)
    for i, model in enumerate(models):
        means = [elliptic[model][m]["mean"] for m in metrics]
        stds = [elliptic[model][m]["std"] for m in metrics]
        positions = [xi + (i - (n - 1) / 2) * width for xi in x]
        ax.bar(positions, means, width, yerr=stds, capsize=3, label=labels[i], color=colors[i])

    ax.set_xticks(list(x))
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on Elliptic (temporal test split, 5 seeds)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, "model_comparison.png")
    fig.savefig(out_path, dpi=130)
    print(f"saved {out_path}")


def plot_hybrid_scores():
    with open("agent/results/investigation_results.json") as f:
        cases = json.load(f)

    fig, ax = plt.subplots(figsize=(9, 5))
    for c in cases:
        color = "#e45756" if c["ground_truth"] == "illicit" else "#4c78a8"
        ax.scatter(c["case_id"], c["hybrid_score"], color=color, s=90, zorder=3)

    ax.set_xlabel("Case number")
    ax.set_ylabel("Hybrid risk score")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(range(10))
    ax.set_title("Hybrid score vs. actual outcome, all 10 test cases")
    ax.grid(axis="y", alpha=0.3)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#4c78a8", markersize=10, label="Ground truth: licit"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e45756", markersize=10, label="Ground truth: illicit"),
    ]
    ax.legend(handles=legend_elements)
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, "hybrid_score_by_case.png")
    fig.savefig(out_path, dpi=130)
    print(f"saved {out_path}")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    plot_model_comparison()
    plot_hybrid_scores()
