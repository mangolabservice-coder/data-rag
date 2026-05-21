FROM python:3.11-slim

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies (before copying code for cache efficiency)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# fastembed downloads the Qdrant/bm25 model on first use.
# Pre-download here so container starts faster.
RUN python -c "from fastembed import SparseTextEmbedding; \
               SparseTextEmbedding(model_name='Qdrant/bm25')" || true

# Copy project files
COPY . .

# Create runtime directories
RUN mkdir -p docs data dbt_project/target

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["/entrypoint.sh"]
