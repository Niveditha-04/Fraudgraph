"""
Export the 10 cached investigation cases as static JSON files, so the
dashboard can run as a pure static site with no backend (Hugging Face's free
tier only hosts static Spaces).

The local FastAPI backend (api/main.py) works standalone for anyone running
the repo; this script produces an equivalent static snapshot of the same
cases for the deployed demo.
"""
import json
import os

RESULTS_PATH = "agent/results/investigation_results.json"
OUT_DIR = "dashboard/static/data"


def main():
    with open(RESULTS_PATH) as f:
        cases = json.load(f)

    os.makedirs(OUT_DIR, exist_ok=True)

    summary = [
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
    with open(os.path.join(OUT_DIR, "cases.json"), "w") as f:
        json.dump(summary, f, indent=2)

    for c in cases:
        with open(os.path.join(OUT_DIR, f"case_{c['case_id']}.json"), "w") as f:
            json.dump(c, f, indent=2)

    print(f"exported {len(cases)} cases to {OUT_DIR}/ (cases.json + case_N.json)")


if __name__ == "__main__":
    main()
