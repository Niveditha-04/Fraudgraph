"""
Build investigation cases from the real Elliptic++ scores in
models/results/node_scores.npz. Each case is a wallet node from the test
split (t = 40-49, held out from GNN training) with its GNN illicit
probability, Benford deviation score, hybrid score, and a handful of real
feature values summarized as text for the LLM personas.

Case selection samples across the hybrid-score range, stratified by ground
truth, rather than randomly. A random sample skews toward the licit majority
and might never produce a panel disagreement, which would leave the
human-review branch untested.
"""
import json
from dataclasses import dataclass

import numpy as np

from data.prepare_elliptic_pp import validate_and_cache
from models.hybrid_config import HYBRID_WEIGHT_BENFORD, HYBRID_WEIGHT_GNN

SCORES_PATH = "models/results/node_scores.npz"
BASELINE_COMPARISON_PATH = "models/results/full_baseline_comparison.json"


def _current_gnn_test_auc_pr() -> float:
    with open(BASELINE_COMPARISON_PATH) as f:
        comparison = json.load(f)
    return comparison["elliptic_pp"]["GraphSAGE"]["auc_pr"]["mean"]


@dataclass
class Case:
    case_id: int
    node_idx: int
    ground_truth: str  # "illicit" / "licit" / "unknown" -- for eval only, never shown to the LLM
    gnn_score: float
    benford_score: float
    hybrid_score: float
    evidence_summary: str


def _label_to_str(y: int) -> str:
    return {0: "licit", 1: "illicit", 2: "unknown"}[y]


def _min_max(x: np.ndarray) -> np.ndarray:
    finite = x[np.isfinite(x)]
    lo, hi = finite.min(), finite.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def build_evidence_summary(node_idx: int, feature_names: list[str], x_raw: np.ndarray, gnn_score: float,
                            benford_score: float, hybrid_score: float) -> str:
    row = x_raw[node_idx]
    feat = dict(zip(feature_names, row))
    lines = [
        f"Wallet case #{node_idx}",
        f"- GNN (GraphSAGE) illicit-probability score: {gnn_score:.3f} (0=licit-like, 1=illicit-like; "
        f"model trained on labeled Elliptic++ wallets, temporal holdout test AUC-PR {_current_gnn_test_auc_pr():.3f})",
        f"- Benford's Law deviation score (MAD): {benford_score:.4f} (0=amounts closely follow Benford's "
        f"Law's expected first-digit distribution; higher = more deviation from natural transaction amounts)",
        f"- Combined hybrid score: {hybrid_score:.3f} "
        f"({HYBRID_WEIGHT_GNN:g}*GNN + {HYBRID_WEIGHT_BENFORD:g}*Benford, both normalized 0-1; "
        f"Benford is weighted at {HYBRID_WEIGHT_BENFORD:g} because it was found to predict the illicit "
        f"label at or below chance level on its own)",
        "",
        "Wallet activity summary:",
        f"- total transactions: {feat['total_txs']:.0f} (as sender: {feat['num_txs_as_sender']:.0f}, "
        f"as receiver: {feat['num_txs_as receiver']:.0f})",
        f"- active over {feat['num_timesteps_appeared_in']:.0f} distinct time steps, "
        f"lifetime {feat['lifetime_in_blocks']:.0f} blocks",
        f"- BTC transacted: total={feat['btc_transacted_total']:.4f}, "
        f"mean={feat['btc_transacted_mean']:.4f}, median={feat['btc_transacted_median']:.4f}",
        f"- BTC sent: total={feat['btc_sent_total']:.4f}, BTC received: total={feat['btc_received_total']:.4f}",
        f"- fees paid: total={feat['fees_total']:.6f}",
    ]
    return "\n".join(lines)


def build_test_cases(n_cases: int = 10, seed: int = 42) -> list[Case]:
    scores = np.load(SCORES_PATH)
    gnn_probs = scores["gnn_probs"]
    benford_scores = scores["benford_scores"]
    y = scores["y"]
    test_mask = scores["test_mask"]

    raw_data = validate_and_cache()
    x_raw = raw_data.x.numpy()
    feature_names = raw_data.feature_names

    test_idx = np.where(test_mask)[0]
    valid = test_idx[np.isfinite(benford_scores[test_idx]) & (y[test_idx] != 2)]  # scorable, labeled only

    gnn_norm = _min_max(gnn_probs[valid])
    benford_norm = _min_max(benford_scores[valid])
    hybrid = HYBRID_WEIGHT_GNN * gnn_norm + HYBRID_WEIGHT_BENFORD * benford_norm

    rng = np.random.default_rng(seed)
    n = len(hybrid)
    y_valid = y[valid]

    # Stratify by ground truth first, not just by hybrid-score bucket: illicit
    # is a small minority even within a high-score bucket (GraphSAGE's test
    # precision on Elliptic++ is ~0.10, so most high-scoring nodes are false
    # positives), and score-only sampling tends to return almost all licit
    # cases. Guarantee a meaningful count of each ground-truth class, then
    # vary the hybrid score within each stratum so both confident and
    # borderline cases appear.
    illicit_local = np.where(y_valid == 1)[0]
    licit_local = np.where(y_valid == 0)[0]

    n_illicit_picks = max(3, n_cases // 3)
    n_licit_picks = n_cases - n_illicit_picks

    # within each stratum, spread picks across the hybrid-score range rather
    # than randomly, so some are "confident" and some are "borderline"
    def spread_pick(pool_idx: np.ndarray, k: int) -> list[int]:
        pool_sorted = pool_idx[np.argsort(hybrid[pool_idx])]
        if len(pool_sorted) <= k:
            return list(pool_sorted)
        positions = np.linspace(0, len(pool_sorted) - 1, k).round().astype(int)
        return list(pool_sorted[positions])

    picks = spread_pick(illicit_local, n_illicit_picks) + spread_pick(licit_local, n_licit_picks)
    rng.shuffle(picks)
    picks = picks[:n_cases]

    cases = []
    for i, local_idx in enumerate(picks):
        node_idx = int(valid[local_idx])
        case = Case(
            case_id=i,
            node_idx=node_idx,
            ground_truth=_label_to_str(int(y[node_idx])),
            gnn_score=float(gnn_probs[node_idx]),
            benford_score=float(benford_scores[node_idx]),
            hybrid_score=float(hybrid[local_idx]),
            evidence_summary=build_evidence_summary(
                node_idx, feature_names, x_raw,
                float(gnn_probs[node_idx]), float(benford_scores[node_idx]), float(hybrid[local_idx]),
            ),
        )
        cases.append(case)
    return cases
