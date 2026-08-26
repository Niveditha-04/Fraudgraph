# FraudGraph

[![Tests](https://github.com/Niveditha-04/Fraudgraph/actions/workflows/tests.yml/badge.svg)](https://github.com/Niveditha-04/Fraudgraph/actions/workflows/tests.yml)

A graph neural network scores Bitcoin wallets and transactions for illicit activity. An LLM agent then reviews flagged cases with a three-persona panel, drafts a memo, and routes disagreements to human review.

[Browse the 10 investigated cases](https://niv04-fraudgraph.static.hf.space/) (static and pre-computed, not a live scoring endpoint).

**Tech stack:** PyTorch Geometric, scikit-learn, LangGraph, LangChain, Chroma, FastAPI, Pyvis, pytest, Playwright, Docker.

![Dashboard screenshot](assets/dashboard_screenshot.png)

## Results

Splits are temporal (train on time steps 1-34, validate on 35-39, test on 40-49). Precision and recall are at the default 0.5 threshold.

| Dataset | Model | Precision | Recall | AUC-PR |
|---|---|---|---|---|
| Elliptic (transactions) | Logistic regression | 0.150 | 0.835 | 0.220 |
| Elliptic (transactions) | GraphSAGE | 0.673 | 0.539 | **0.542** |
| Elliptic (transactions) | GAT | 0.115 | 0.753 | 0.372 |
| Elliptic++ (wallets) | Logistic regression | 0.064 | 0.849 | 0.126 |
| Elliptic++ (wallets) | GraphSAGE | 0.096 | 0.978 | **0.428** |
| Elliptic++ (wallets) | GAT | 0.154 | 0.886 | 0.362 |

![Model comparison on Elliptic](assets/model_comparison.png)

Tuning the threshold on validation data lifts GAT's F1 on Elliptic from 0.199 to 0.402, and GraphSAGE still ranks first on AUC-PR.

## Benford's Law

| Score on Elliptic++ test | Precision | Recall | AUC-PR |
|---|---|---|---|
| GNN alone | 0.096 | 0.978 | **0.428** |
| Benford alone | 0.038 | 0.773 | 0.038 |
| 0.7 GNN + 0.3 Benford | 0.080 | 0.977 | 0.232 |

The blend is worse than the GNN alone, so the Benford weight in `models/hybrid_config.py` is set to 0.

## Investigation agent

10 test cases (3 illicit, 7 licit) went through the panel, and 6 were sent to human review.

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
python -m models.run_benford          # per-wallet scores used by the agent
python -m rag.build_vectorstore       # build the vector store from rag/documents/
python -m agent.run_investigation     # run the agent (calls the Anthropic API)
uvicorn api.main:app --reload         # dashboard and API at localhost:8000
python -m pytest tests/ -v            # tests
```

## Limitations

- The hybrid score is the GNN score alone, with no second predictive signal.
- The Elliptic++ GraphSAGE run used 16 hidden units and 25 epochs, so its 0.428 AUC-PR is a lower bound.
- The panel sees aggregate wallet statistics rather than neighbor structure, and no case reached a unanimous illicit verdict.
- Ten cases is too few to judge the panel, and prompt injection is untested.

## License

MIT, see [LICENSE](LICENSE).
