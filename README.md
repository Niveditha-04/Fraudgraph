# FraudGraph

[![Tests](https://github.com/Niveditha-04/Fraudgraph/actions/workflows/tests.yml/badge.svg)](https://github.com/Niveditha-04/Fraudgraph/actions/workflows/tests.yml)

A graph neural network scores Bitcoin wallets and transactions for illicit activity. An LLM agent then reviews flagged cases with a three-persona panel, drafts a memo, and sends any case that isn't clearly settled, whether uncertain or split, to human review.

[Browse the 10 investigated cases](https://niv04-fraudgraph.static.hf.space/) (static and pre-computed, not a live scoring endpoint).

**Tech stack:** PyTorch Geometric, scikit-learn, LangGraph, LangChain, Chroma, FastAPI, Pyvis, pytest, Playwright, Docker.

![Dashboard screenshot](assets/dashboard_screenshot.png)

## Results

Splits are temporal (train on time steps 1-34, validate on 35-39, test on 40-49). Elliptic++'s GraphSAGE and GAT train on isolated per-split subgraphs with no cross-split edges (see "Wallet-graph leakage" below); every other model and Elliptic itself needed no such fix. Each model ran 5 seeds (0-4); thresholds are tuned by maximizing F1 on the validation set. Random Forest and XGBoost use no row or column subsampling, so they are exactly reproducible and their std is 0, as is Logistic Regression's.

**Elliptic (transactions)**

| Model | AUC-PR | Precision@0.5 | Recall@0.5 | Precision@tuned | Recall@tuned |
|---|---|---|---|---|---|
| Random Forest | 0.671 ± 0.002 | 0.866 ± 0.008 | 0.590 ± 0.001 | 0.968 ± 0.008 | 0.575 ± 0.004 |
| XGBoost | 0.671 ± 0.000 | 0.782 ± 0.000 | 0.602 ± 0.000 | 0.926 ± 0.000 | 0.590 ± 0.000 |
| Logistic regression | 0.220 ± 0.000 | 0.150 ± 0.000 | 0.835 ± 0.000 | 0.295 ± 0.000 | 0.489 ± 0.000 |
| GraphSAGE | **0.591 ± 0.026** | 0.767 ± 0.107 | 0.507 ± 0.035 | 0.825 ± 0.050 | 0.486 ± 0.017 |
| GAT | 0.447 ± 0.030 | 0.182 ± 0.072 | 0.692 ± 0.098 | 0.680 ± 0.088 | 0.319 ± 0.022 |

**Elliptic++ (wallets)**

| Model | AUC-PR | Precision@0.5 | Recall@0.5 | Precision@tuned | Recall@tuned |
|---|---|---|---|---|---|
| Random Forest | 0.193 ± 0.004 | 0.286 ± 0.014 | 0.118 ± 0.007 | 0.206 ± 0.016 | 0.528 ± 0.034 |
| XGBoost | 0.177 ± 0.000 | 0.200 ± 0.000 | 0.267 ± 0.000 | 0.200 ± 0.000 | 0.277 ± 0.000 |
| Logistic regression | 0.126 ± 0.000 | 0.064 ± 0.000 | 0.849 ± 0.000 | 0.167 ± 0.000 | 0.325 ± 0.000 |
| GraphSAGE | **0.276 ± 0.043** | 0.117 ± 0.029 | 0.810 ± 0.243 | 0.296 ± 0.096 | 0.368 ± 0.111 |
| GAT | 0.160 ± 0.082 | 0.064 ± 0.016 | 0.817 ± 0.280 | 0.127 ± 0.060 | 0.477 ± 0.244 |

![Model comparison on Elliptic, temporal test split, 5 seeds](assets/model_comparison.png)

On Elliptic, the tree baselines (Random Forest and XGBoost, statistically tied at 0.671) now beat both GNNs on AUC-PR. On Elliptic++, GraphSAGE still ranks first on average, but with much more seed-to-seed variance than any other model (± 0.043, next-highest ± 0.004) and no longer by the wide margin the single pre-fix run suggested, see below.

### Local-feature ablation

Random Forest on Elliptic using only the 93 local transaction features (dropping the 72 one-hop neighbor aggregates, `experiments/rf_local_only.py`) scores 0.6605 ± 0.0001 AUC-PR across the same 5 seeds, against 0.6708 ± 0.0015 with all 165 features (the unrounded values behind the 0.671 ± 0.002 in the table above). Losing the aggregated features costs about 0.010 AUC-PR, and the local-only score still clears GraphSAGE's full-feature score (0.591), so the aggregated features are not the reason the tree models beat the graph models here.

### Wallet-graph leakage

Elliptic++'s wallet graph originally shared one set of edges across all three splits, so a node's embedding could aggregate a neighbor's features from outside its own time range during message passing. 193,829 of 2,868,964 edges (6.8%) connected wallets from different splits, 139,273 of them train-test. Fixed by building each split as its own subgraph (train 1-34, val 35-39, test 40-49, `models/data_utils_pp.py`'s `prepare_pp_data_no_leakage`). Base Elliptic already had zero cross-split edges and needed no fix (`models/check_elliptic_pp_leakage.py`).

Fixing the leak dropped GraphSAGE's Elliptic++ AUC-PR from 0.428 to 0.276, and GAT's from 0.362 to 0.160, across the 5-seed mean in the table above.

A single-seed run of the fix (seed 42, not one of the 5 seeds above) initially put GraphSAGE and GAT's Elliptic++ AUC-PR at 0.055 and 0.078, both below every baseline. Across the 5 seeds above, that seed turns out to be an unusually bad draw: full-batch GNN training at this hidden size and patience is this unstable on Elliptic++, so a single seed does not represent it reliably. The leak itself, and the fact that it was inflating the pre-fix numbers (0.428 and 0.362), are not in question either way.

## Benford's Law

| Score on Elliptic++ test | Precision | Recall | AUC-PR |
|---|---|---|---|
| GNN alone | 0.096 | 0.978 | **0.428** |
| Benford alone | 0.038 | 0.773 | 0.038 |
| 0.7 GNN + 0.3 Benford | 0.080 | 0.977 | 0.232 |

The blend is worse than the GNN alone, so the Benford weight in `models/hybrid_config.py` is set to 0. This table predates the wallet-graph leakage fix above and still uses the pre-fix 0.428 GNN score; it has not been rerun on the leakage-fixed subgraph.

## Investigation agent

10 test cases (3 illicit, 7 licit) went through the panel, and 5 were sent to human review.

![Hybrid score by case](assets/hybrid_score_by_case.png)

## Data

- **Elliptic** ([Weber et al., KDD 2019](https://arxiv.org/abs/1908.02591)): 203,769 transactions, 234,355 edges, 49 time steps, 4,545 illicit and 42,019 licit labels.
- **Elliptic++** ([Elmougy and Liu, KDD 2023](https://github.com/git-disl/EllipticPlusPlus)): 822,942 wallets, 14,266 illicit and 251,088 licit labels, 2,868,964 edges.

![Illicit transactions per time step](assets/illicit_per_timestep.png)

## How it works

```mermaid
flowchart LR
    A[Case and hybrid score] --> B[3 personas] --> C{Unanimous?}
    C -->|yes| D[Retrieve typology text]
    C -->|no| E[Human review] --> D
    D --> F[Draft memo with citations]
```

- GraphSAGE and GAT are trained on a temporal split with a class-weighted loss, against a logistic regression baseline.
- Retrieval uses five FATF and FinCEN guidance PDFs embedded into Chroma with a local MiniLM model.
- The agent is a LangGraph graph, and human review is simulated with a majority-vote rule.
- A FastAPI app and a static dashboard serve the cached cases with a Pyvis subgraph for each.

## How to run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                  # set ANTHROPIC_API_KEY
python -m models.run_elliptic         # baseline, GraphSAGE, GAT on Elliptic
python -m models.run_elliptic_pp      # same on Elliptic++ (needs the data files)
python -m models.run_full_baseline_comparison  # Random Forest, XGBoost, logistic regression, GraphSAGE, GAT, 5 seeds, both datasets
python -m models.run_benford          # per-wallet scores used by the agent
python -m rag.build_vectorstore       # build the vector store from rag/documents/
python -m agent.run_investigation     # run the agent (calls the Anthropic API)
uvicorn api.main:app --reload         # dashboard and API at localhost:8000
python -m pytest tests/ -v            # tests
```

## Limitations

- The hybrid score is the GNN score alone, with no second predictive signal.
- The Elliptic++ GraphSAGE and GAT runs still use 16 hidden units, 25 epochs and patience 6, now on leakage-fixed subgraphs; both are far more seed-sensitive there than on Elliptic or than any non-graph model, so a single run is not representative.
- The Benford's Law table above has not been rerun since the leakage fix and still compares against the pre-fix GNN score.
- The panel sees aggregate wallet statistics rather than neighbor structure, and no case reached a unanimous illicit verdict.
- Ten cases is too few to judge the panel, and prompt injection is untested.

## License

MIT, see [LICENSE](LICENSE).
