# Smart Manufacturing Real-Time Platform
# Python 3.11 slim image with build deps for scikit-learn/numpy.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System build tools needed by some wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

# Install Python deps first (better layer caching)
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy application source
COPY . .

# Train the model at build time so the image is self-contained
RUN python 01-Predictive-Maintenance/train_model.py || echo "model training skipped"

EXPOSE 8000 8501

# Default: run the real-time API. Override with docker-compose for the dashboard.
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
