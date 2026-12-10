#!/usr/bin/env bash
set -euo pipefail

PG_USER="${1:-${POSTGRES_USER:-}}"
PG_PASS="${2:-${POSTGRES_PASSWORD:-}}"
APP_DB="${3:-rag_db}"
PG_HOST="${4:-127.0.0.1}"
PG_PORT="${5:-5432}"

if [[ -z "$PG_USER" || -z "$PG_PASS" ]]; then
  echo "Usage: $0 <pg_user> <pg_password> [app_db] [host] [port]" >&2
  exit 1
fi

PG_CONFIG="$(command -v pg_config || find /usr/lib/postgresql -name pg_config -type f 2>/dev/null | sort -V | tail -n1)"
PKG_LIBDIR="$("${PG_CONFIG}" --pkglibdir)"
EXT_DIR="$("${PG_CONFIG}" --sharedir)/extension"
PG_VER="$("${PG_CONFIG}" --version | awk '{print $2}' | cut -d. -f1)"
if [[ ! -f "${PKG_LIBDIR}/pg_textsearch.so" || ! -f "${EXT_DIR}/pg_textsearch.control" ]]; then
  DEBIAN_FRONTEND=noninteractive apt-get update && apt-get install -y --no-install-recommends build-essential ca-certificates git "postgresql-server-dev-${PG_VER}" && rm -rf /var/lib/apt/lists/*
  rm -rf /tmp/pg_textsearch && git clone --depth 1 https://github.com/timescale/pg_textsearch.git /tmp/pg_textsearch
  make -C /tmp/pg_textsearch PG_CONFIG="${PG_CONFIG}" -j"$(nproc)" && make -C /tmp/pg_textsearch PG_CONFIG="${PG_CONFIG}" install && rm -rf /tmp/pg_textsearch
fi

docker-entrypoint.sh postgres -c shared_preload_libraries=pg_textsearch &
PG_PID=$!

until pg_isready -h "$PG_HOST" -p "$PG_PORT" -d postgres >/dev/null 2>&1; do
  sleep 0.3
done

export PGPASSWORD="$PG_PASS"

psql -h "$PG_HOST" -p "$PG_PORT" -U "$PG_USER" -d postgres -v ON_ERROR_STOP=1 <<SQL
ALTER USER "${PG_USER}" WITH PASSWORD '${PG_PASS}';
SELECT format('CREATE DATABASE %I OWNER %I', '${APP_DB}', '${PG_USER}')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = '${APP_DB}')\gexec
SQL

psql -h "$PG_HOST" -p "$PG_PORT" -U "$PG_USER" -d "$APP_DB" -v ON_ERROR_STOP=1 <<'SQL'
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_textsearch;

-- The RAG schema is owned by pg_driver.ensure_schema() (the source of
-- truth): docs hold ONLY the init-file fields (file_name is the story's
-- unique idempotency key); the story's ppl_* metrics are the monitor's
-- health indicator (the event score), never stored here.
CREATE TABLE IF NOT EXISTS docs (
    id              BIGSERIAL PRIMARY KEY,
    title           TEXT NOT NULL,
    file_name       TEXT NOT NULL UNIQUE,
    date            DATE NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id              BIGSERIAL PRIMARY KEY,
    doc_id          BIGINT NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
    prev_chunk_id   BIGINT NOT NULL DEFAULT 0,
    next_chunk_id   BIGINT NOT NULL DEFAULT 0,
    "offset"        INTEGER NOT NULL CHECK ("offset" >= 0),
    len             INTEGER NOT NULL CHECK (len > 0),
    embedding       vector(1024) NOT NULL,
    raw_text        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_offset ON chunks (doc_id, "offset");

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_chunks_raw_text_bm25
    ON chunks USING bm25 (raw_text)
    WITH (text_config = 'english');

SQL

wait "$PG_PID"
