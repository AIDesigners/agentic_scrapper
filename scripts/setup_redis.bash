#!/usr/bin/env bash
#
# setup_redis.bash - Check / set up the pipeline's Redis database.
#
# The pipeline keeps exactly one key (redis_driver.RedisDBClient):
#
#   crawler_visited_urls  - SET of already-crawled URLs (the shared
#                           visited-URL dedupe between the generic and the
#                           Yahoo crawler)
#
# on db 0, without authentication. The key is created lazily on the first
# SADD, so "setup" here means: reachability + server health (version,
# persistence mode), the key type sanity check (a wrong-type key would break
# every crawler with WRONGTYPE), and a state report. The script NEVER deletes
# or flushes anything - it is idempotent and non-destructive.
#
# Usage:
#   bash scripts/setup_redis.bash
#
# Environment overrides (all optional):
#   REDIS_HOST  server hostname   (default: redis - the docker-compose service)
#   REDIS_PORT  server port       (default: 6379)
#   REDIS_DB    database number   (default: 0)
#
# Exit codes: 0 = healthy, 1 = failure.

set -euo pipefail

REDIS_HOST="${REDIS_HOST:-redis}"
REDIS_PORT="${REDIS_PORT:-6379}"
REDIS_DB="${REDIS_DB:-0}"
VISITED_KEY="crawler_visited_urls"

rc() { redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" -n "$REDIS_DB" "$@"; }

# --- Reachability ---------------------------------------------------------------
ping=$(rc PING 2>/dev/null || true)
if [[ "$ping" != "PONG" ]]; then
    echo "ERROR: Redis at ${REDIS_HOST}:${REDIS_PORT} (db ${REDIS_DB}) does not answer PING." >&2
    exit 1
fi
echo "OK: PING -> PONG"

# --- Server health ----------------------------------------------------------------
version=$(rc INFO server | awk -F: '/^redis_version:/{print $2; exit}')
echo "OK: server version ${version}"

aof=$(rc CONFIG GET appendonly | awk 'NR==2{print $1}')
if [[ "$aof" != "yes" ]]; then
    echo "WARN: appendonly is '${aof}' (the docker-compose stack runs '--appendonly yes'; without AOF the visited set is lost on a server restart)." >&2
fi

# --- Pipeline key sanity ------------------------------------------------------------
exists=$(rc EXISTS "$VISITED_KEY")
if [[ "$exists" == "0" ]]; then
    echo "OK: key '$VISITED_KEY' not created yet (it is auto-created on the first SADD)"
else
    typ=$(rc TYPE "$VISITED_KEY")
    if [[ "$typ" != "set" ]]; then
        echo "ERROR: key '$VISITED_KEY' exists but is of type '$typ' (expected 'set' - the crawler would fail with WRONGTYPE). Inspect and fix it manually; this script never deletes keys." >&2
        exit 1
    fi
    count=$(rc SCARD "$VISITED_KEY")
    echo "OK: key '$VISITED_KEY' is a set with $count visited URL(s)"
fi

# --- State report ----------------------------------------------------------------------
dbsize=$(rc DBSIZE)
echo "OK: db ${REDIS_DB} holds $dbsize key(s) in total"

echo "Done: Redis is ready."
