FROM python:3.11-slim

WORKDIR /app

# Hugging Face Spaces expects the app to listen on port 7860.
ENV PORT=7860
EXPOSE 7860

# The API only serves cached results, so it needs just FastAPI and uvicorn
# (versions match requirements.txt), not the full training stack.
RUN pip install --no-cache-dir fastapi==0.141.1 uvicorn==0.52.4

COPY api/ ./api/
COPY dashboard/static/ ./dashboard/static/
COPY agent/results/investigation_results.json ./agent/results/investigation_results.json

# dashboard/static/graphs/*.html are pre-rendered by
# `python -m dashboard.precompute_case_graphs` and committed, so the image
# does not need torch, PyG or pyvis.

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
