"""
Thin FastAPI backend serving the 10 cached investigation cases: case lookup,
hybrid score, persona verdicts and the final memo.

It serves precomputed results (agent/results/investigation_results.json)
rather than calling the LLM on every request, so the demo works without live
API credits and without per-page-load latency or cost. A live endpoint could
call the LangGraph agent (agent/graph.py) for a new case.
"""
import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

RESULTS_PATH = "agent/results/investigation_results.json"
GRAPHS_DIR = "dashboard/static/graphs"

app = FastAPI(title="FraudGraph API", description="GNN + agentic AML investigation demo")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


def _load_cases() -> list[dict]:
    if not os.path.exists(RESULTS_PATH):
        return []
    with open(RESULTS_PATH) as f:
        return json.load(f)


@app.get("/api/cases")
def list_cases():
    cases = _load_cases()
    return [
        {
            "case_id": c["case_id"],
            "node_idx": c["node_idx"],
            "ground_truth": c["ground_truth"],
            "hybrid_score": c["hybrid_score"],
            "status": c["status"],
            "consensus_verdict": c["consensus_verdict"],
            "triggered_human_review": c["triggered_human_review"],
        }
        for c in cases
    ]


@app.get("/api/cases/{case_id}")
def get_case(case_id: int):
    cases = _load_cases()
    for c in cases:
        if c["case_id"] == case_id:
            return c
    raise HTTPException(status_code=404, detail=f"case {case_id} not found")


@app.get("/api/health")
def health():
    return {"status": "ok", "cases_loaded": len(_load_cases())}


if os.path.isdir(GRAPHS_DIR):
    app.mount("/graphs", StaticFiles(directory=GRAPHS_DIR), name="graphs")

if os.path.isdir("dashboard/static"):
    app.mount("/", StaticFiles(directory="dashboard/static", html=True), name="dashboard")
