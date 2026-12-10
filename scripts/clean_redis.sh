#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# clean_redis.sh - purge the crawler's visited-URL keys for a fresh start.
#
# Deletes the Redis keys that track already-visited URLs so a new crawler
# run starts with a clean slate. The visited URLs live in the
# "crawler_visited_urls:" namespace as INDIVIDUAL STRING keys (one key per
# URL: "crawler_visited_urls:<url>") - see RedisDBClient - so this script
# enumerates the namespace with SCAN (NOT SCARD: the dedicated per-user
# account is ACL-restricted to @string + exists/del/scan/ttl/expire) and
# DELs the per-URL keys. The "__init__" seed marker (a non-URL key seeded
# by docker/init_redis.sh) is left untouched. Targeted DEL of the namespace,
# NOT FLUSHDB: any other keys in the database are left untouched.
#
# Authentication mirrors the compose / app_conf per-service scheme: the
# dedicated per-user account ${USERNAME}_redis / ${SSH_PASSWORD}_redis
# (provisioned by docker/init_redis.sh), derived from the compose base pair
# (USERNAME / SSH_PASSWORD) - resolved from the environment, else from the
# "env" section of ~/app.conf (the same source of truth the agents use at
# connect time). All of it is overridable via environment variables:
#   REDIS_HOST        (default: redis - the docker-compose service)
#   REDIS_PORT        (default: 6379)
#   REDIS_DB          (default: 0)
#   REDIS_USER        (default: ${USERNAME}_redis)
#   REDIS_PASSWORD    (default: ${SSH_PASSWORD}_redis)
#   REDIS_KEY_PREFIX  (default: crawler_visited_urls - see RedisDBClient)
#   APP_CONF_FILE     (credentials file, default: ~/app.conf)
#
# Usage:
#   ./scripts/clean_redis.sh
#   REDIS_KEY_PREFIX=other_prefix ./scripts/clean_redis.sh
#   REDIS_HOST=localhost ./scripts/clean_redis.sh   # on the host machine
# ---------------------------------------------------------------------------
set -euo pipefail

REDIS_HOST="${REDIS_HOST:-redis}"
REDIS_PORT="${REDIS_PORT:-6379}"
REDIS_DB="${REDIS_DB:-0}"
APP_CONF_FILE="${APP_CONF_FILE:-$HOME/app.conf}"
# Resolve the compose base pair (USERNAME / SSH_PASSWORD): explicit
# REDIS_USER / REDIS_PASSWORD override it; otherwise the base pair comes from
# the environment, else from the "env" section of ~/app.conf (the same source
# of truth the agents use at connect time). If no base pair can be resolved,
# fall back to no auth (e.g. a local unauthenticated redis).
if [[ -z "${USERNAME:-}" || -z "${SSH_PASSWORD:-}" ]]; then
  if [[ -r "$APP_CONF_FILE" ]]; then
    base_user="" base_pass=""
    read -r base_user base_pass < <(python3 - "$APP_CONF_FILE" <<'PY'
import json, sys
try:
    with open(sys.argv[1], encoding="utf-8") as f:
        env = json.load(f).get("env", {})
    if not isinstance(env, dict):
        env = {}
    print(str(env.get("USERNAME", "")).strip() + "\t" + str(env.get("SSH_PASSWORD", "")).strip())
except Exception:
    print("\t")
PY
    ) || true
    USERNAME="${USERNAME:-$base_user}"
    SSH_PASSWORD="${SSH_PASSWORD:-$base_pass}"
  fi
fi
if [[ -n "${USERNAME:-}" && -n "${SSH_PASSWORD:-}" ]]; then
  REDIS_USER="${REDIS_USER:-${USERNAME}_redis}"
  REDIS_PASSWORD="${REDIS_PASSWORD:-${SSH_PASSWORD}_redis}"
else
  REDIS_USER="${REDIS_USER:-}"
  REDIS_PASSWORD="${REDIS_PASSWORD:-}"
fi
REDIS_KEY_PREFIX="${REDIS_KEY_PREFIX:-crawler_visited_urls}"

# Build the redis-cli base args: add --user only when a user is set (so an
# unauthenticated local redis still works). The password is taken from
# REDISCLI_AUTH (cleaner than -a: it never appears on the command line).
RCLI_ARGS=(-h "$REDIS_HOST" -p "$REDIS_PORT" -n "$REDIS_DB")
if [[ -n "$REDIS_USER" ]]; then
  RCLI_ARGS+=(--user "$REDIS_USER")
fi
rcli() {
  if [[ -n "$REDIS_PASSWORD" ]]; then
    REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli "${RCLI_ARGS[@]}" "$@"
  else
    redis-cli "${RCLI_ARGS[@]}" "$@"
  fi
}

# Fail fast if the server is unreachable or the credentials are wrong. Note:
# redis-cli exits 0 even when the server replies with an error (e.g. NOAUTH
# on a wrong / missing auth), so match the PONG reply instead of relying on
# the exit status.
ping_out="$(rcli PING 2>/dev/null || true)"
if [[ "$ping_out" != "PONG" ]]; then
  echo "ERROR: Redis at ${REDIS_HOST}:${REDIS_PORT} (db ${REDIS_DB}) did not answer PONG (got: ${ping_out:-<no reply>}). Check the host/port and the credentials (REDIS_USER/REDIS_PASSWORD)." >&2
  exit 1
fi

seed="${REDIS_KEY_PREFIX}:__init__"
# Enumerate the per-URL keys of the namespace (SCAN, not SCARD), excluding the
# "__init__" seed marker (a non-URL key). "|| true": grep exits 1 on no match.
mapfile -t url_keys < <(rcli --scan --pattern "${REDIS_KEY_PREFIX}:*" | grep -vxF "$seed" || true)
before=${#url_keys[@]}

if (( before > 0 )); then
  rcli DEL "${url_keys[@]}" >/dev/null
fi

mapfile -t after_keys < <(rcli --scan --pattern "${REDIS_KEY_PREFIX}:*" | grep -vxF "$seed" || true)
after=${#after_keys[@]}

echo "Redis ${REDIS_HOST}:${REDIS_PORT} db=${REDIS_DB} user=${REDIS_USER:-default} ${REDIS_KEY_PREFIX}:* keys: ${before} -> ${after}"
