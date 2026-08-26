"""
Single source of truth for the hybrid score weighting, shared by
models/run_benford.py and agent/case_data.py.

Benford's Law deviation, evaluated directly against the ground-truth label
(models/evaluate_hybrid_score.py), predicts illicit status at or below
chance level: standalone AUC-PR 0.038 against a 4.49% base rate. Blending
it into the hybrid score at any positive weight can only pull the score away
from the GNN's own above-chance signal. The hybrid score is therefore the
GNN score alone until a genuinely predictive second signal replaces
Benford.
"""

HYBRID_WEIGHT_GNN = 1.0
HYBRID_WEIGHT_BENFORD = 0.0
