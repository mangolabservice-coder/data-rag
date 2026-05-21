#!/usr/bin/env bash
set -euo pipefail

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║              data-rag  ·  starting up               ║"
echo "╚══════════════════════════════════════════════════════╝"

# ── 1. Wait for Ollama ────────────────────────────────────────────────────────
echo ""
echo "⏳ Waiting for Ollama at ${OLLAMA_HOST} ..."
RETRY=0
MAX=40
until curl -sf --max-time 5 "${OLLAMA_HOST}/api/tags" > /dev/null 2>&1; do
    RETRY=$((RETRY + 1))
    if [ $RETRY -ge $MAX ]; then
        echo "❌ Ollama did not become ready after ${MAX} attempts. Exiting."
        exit 1
    fi
    echo "   [${RETRY}/${MAX}] Ollama not ready yet — retrying in 5s..."
    sleep 5
done
echo "✅ Ollama is ready."

# ── 2. Pull required models ───────────────────────────────────────────────────
echo ""
echo "📥 Pulling LLM model: ${LLM_MODEL}"
ollama pull "${LLM_MODEL}"

echo "📥 Pulling embed model: ${EMBED_MODEL}"
ollama pull "${EMBED_MODEL}"

# ── 3. Wait for Qdrant ────────────────────────────────────────────────────────
echo ""
echo "⏳ Waiting for Qdrant at ${QDRANT_HOST} ..."
RETRY=0
until curl -sf --max-time 5 "${QDRANT_HOST}/readyz" > /dev/null 2>&1; do
    RETRY=$((RETRY + 1))
    if [ $RETRY -ge 20 ]; then
        echo "❌ Qdrant did not become ready. Exiting."
        exit 1
    fi
    echo "   [${RETRY}/20] Qdrant not ready — retrying in 3s..."
    sleep 3
done
echo "✅ Qdrant is ready."

# ── 4. Run ingestion if collection is empty ───────────────────────────────────
echo ""
COLLECTION_COUNT=$(curl -sf "${QDRANT_HOST}/collections" | python3 -c \
    "import sys,json; d=json.load(sys.stdin); \
     cols=[c['name'] for c in d.get('result',{}).get('collections',[])]; \
     print(len(cols))" 2>/dev/null || echo "0")

if [ "$COLLECTION_COUNT" -eq "0" ]; then
    echo "📄 No collections found — running ingestion pipeline..."
    python ingest.py
    echo "✅ Ingestion complete."
else
    echo "📦 Qdrant collection already exists — skipping ingestion."
    echo "   To re-index: docker exec -it data-rag-app python ingest.py"
fi

# ── 5. Run dbt transforms ─────────────────────────────────────────────────────
echo ""
echo "🔄 Running dbt transforms..."
cd /app/dbt_project && dbt run --profiles-dir . --project-dir . 2>/dev/null || \
    echo "⚠  dbt run failed (no data yet — will succeed after first ingestion)."
cd /app

# ── 6. Start the agent ────────────────────────────────────────────────────────
echo ""
echo "🚀 Starting data-rag agent..."
echo "   Type /stats to see DuckDB index analytics"
echo "   Type /parquet to export data (Iceberg-ready Parquet files)"
echo ""
exec python main.py
