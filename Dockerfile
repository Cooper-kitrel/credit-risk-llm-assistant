# Credit risk LLM assistant: Streamlit app serving the trained model.
#
# Build (after the model exists in models/, via `python -m src.finalize` or `dvc pull`):
#     docker build -t credit-risk-assistant .
# Run (the API key is passed at run time and is never baked into the image):
#     docker run --rm -p 8501:8501 --env-file .env credit-risk-assistant
# Then open http://localhost:8501

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# XGBoost needs the OpenMP runtime, which the slim image doesn't include
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first, so code changes don't reinstall packages.
# On Linux, requirements.txt installs the CPU-only XGBoost build (no 336 MB GPU dependency).
COPY requirements.txt .
RUN pip install --default-timeout=120 --retries 10 -r requirements.txt

# Only what the app needs at run time (see .dockerignore: no data, .env, MLflow store, or notebooks)
COPY configs/ configs/
COPY src/ src/
COPY .streamlit/ .streamlit/
COPY models/credit_risk_model.joblib models/model_metadata.json models/

# Run as a non-root user
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
