#!/usr/bin/env bash
set -euo pipefail

BACKUP_DIR="${BACKUP_DIR:-./backups}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP_DIR"

if [[ -n "${DATABASE_URL:-}" ]]; then
  PG_DSN="${DATABASE_URL/+asyncpg/}"
  echo "Backing up PostgreSQL -> $BACKUP_DIR/pg_${TIMESTAMP}.sql.gz"
  pg_dump "$PG_DSN" | gzip > "$BACKUP_DIR/pg_${TIMESTAMP}.sql.gz"
fi

if [[ -n "${QDRANT_URL:-}" ]]; then
  echo "Triggering Qdrant snapshot..."
  curl -fsS -X POST "${QDRANT_URL%/}/collections/${RAG_COLLECTION:-chatbot_knowledge}/snapshots" > "$BACKUP_DIR/qdrant_${TIMESTAMP}.json"
fi

echo "Backup complete."
