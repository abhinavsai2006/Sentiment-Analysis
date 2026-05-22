# ══════════════════════════════════════════════════════════════
# Multi-Domain Sentiment Analysis Research System
# Production Docker Image
# ══════════════════════════════════════════════════════════════

FROM python:3.11-slim AS base

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY src/ src/
COPY api/ api/
COPY datasets/ datasets/

# Environment
ENV PYTHONPATH=/app/src:/app
ENV PYTHONHASHSEED=42
ENV PYTHONUNBUFFERED=1

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api.serve:app", "--host", "0.0.0.0", "--port", "8000"]
