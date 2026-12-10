#!/usr/bin/env bash
#
# setup_redis.bash - Check / set up the pipeline's Redis database.
#
# The pipeline keeps the visited URLs in the "crawler_visited_urls:"
# namespace as INDIVIDUAL STRING keys (one key per URL:
# "crawler_visited_urls:<url>", the shared visited-URL dedupe between
# the generic and the Yahoo crawler) - see RedisDBClient. NOT a single
# SET: the dedicated per-user account (${USERNAME}_redis /
# ${SSH_PASSWORD}_redis, provisioned by docker/init_redis.sh) is
# ACL-restricted to @string + exists/del/scan/ttl/expire, so the @set
# commands (SCARD & co) are not available and the state is inspected
# with EXISTS / SCAN only.
#
# "Setup" here means: reachability + auth (PING), the namespace state
# (the "__init__" seed marker must be present - docker/init_redis.sh
# seeds it and it must never be deleted; the per-URL keys are counted
# with SCAN, the seed excluded) and a state report. The script NEVER
# deletes or flushes anything - it is idempotent and non-destructive.
#
# Credentials: the dedicated per-user account, composed from the
# app.conf base pair (the same source of truth setup_rabbitmq.bash
# reads):
#   username = "${USERNAME}_redis", password = "${SSH_PASSWORD}_redis"
# (falls back to the USERNAME / SSH_PASSWORD env vars, and to no auth
# for an unauthenticated local redis). Override with REDIS_USER /
# REDIS_PASSWORD.
#
# Usage:
#   bash scripts/setup_redis.bash
#
# Environment overrides (all optional):
#   REDIS_HOST     server hostname     (default: redis - the docker-compose service)
#   REDIS_PORT     server port         (default: 6379)
#   REDIS_DB       database number     (default: 0)
#   REDIS_USER     account username    (default: app.conf env.USERNAME + "_redis")
#   REDIS_PASSWORD account password    (default: app.conf env.SSH_PASSWORD + "_redis")
#   APP_CONF_FILE  credentials file    (default: ~/app.conf)
#
# Exit codes: 0 = healthy, 1 = failure.

set -euo pipefail

REDIS_HOST="${REDIS_HOST:-redis}"
REDIS_PORT="${REDIS_PORT:-6379}"
REDIS_DB="${REDIS_DB:-0}"
VISITED_PREFIX="crawler_visited_urls"
SEED_KEY="${VISITED_PREFIX}:__init__"
APP_CONF_FILE="${APP_CONF_FILE:-$HOME/app.conf}"

# --- Credentials --------------------------------------------------------------
# The dedicated per-user account: explicit REDIS_USER / REDIS_PASSWORD win,
# else it is composed from the app.conf base pair (env.USERNAME /
# env.SSH_PASSWORD), else from the USERNAME / SSH_PASSWORD env vars, else
# no auth at all (an unauthenticated local redis).
if [[ -z "${REDIS_USER:-}" && -z "${REDIS_PASSWORD:-}" ]]; then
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
    )
    base_user="${base_user:-${USERNAME:-}}"
    base_pass="${base_pass:-${SSH_PASSWORD:-}}"
    if [[ -n "$base_user" && -n "$base_pass" ]]; then
        REDIS_USER="${base_user}_redis"
        REDIS_PASSWORD="${base_pass}_redis"
    fi
fi
REDIS_USER="${REDIS_USER:-}"
REDIS_PASSWORD="${REDIS_PASSWORD:-}"

# Build the redis-cli base args: add --user only when a password is set
# too (redis-cli's --user sends "AUTH <user> <pass>" and requires a
# password - an unauthenticated local redis still works). The password is
# taken from REDISCLI_AUTH (cleaner than -a: it never appears on the
# command line).
RCLI_ARGS=(-h "$REDIS_HOST" -p "$REDIS_PORT" -n "$REDIS_DB")
if [[ -n "$REDIS_USER" && -n "$REDIS_PASSWORD" ]]; then
  RCLI_ARGS+=(--user "$REDIS_USER")
fi
rcli() {
  if [[ -n "$REDIS_PASSWORD" ]]; then
    REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli "${RCLI_ARGS[@]}" "$@"
  else
    redis-cli "${RCLI_ARGS[@]}" "$@"
  fi
}

# --- Reachability + auth --------------------------------------------------------
# PING also proves the credentials: a wrong / missing account fails here
# (the dedicated account's ACL allows ping, exists and scan - nothing
# more, so there is no version / persistence detail to report).
ping=$(rcli PING 2>/dev/null || true)
if [[ "$ping" != "PONG" ]]; then
    echo "ERROR: Redis at ${REDIS_HOST}:${REDIS_PORT} (db ${REDIS_DB}) does not answer PING (check the host/port and the credentials: ${REDIS_USER:-no user})." >&2
    exit 1
fi
echo "OK: PING -> PONG (user: ${REDIS_USER:-default})"

# --- Namespace state --------------------------------------------------------------
seed_exists=$(rcli EXISTS "$SEED_KEY")
if [[ "$seed_exists" != "1" ]]; then
    echo "ERROR: the seed marker '$SEED_KEY' is missing (docker/init_redis.sh seeds it on start and it must never be deleted - the data volume may have been wiped or the namespace flushed)." >&2
    exit 1
fi
echo "OK: seed marker '$SEED_KEY' present"

# Enumerate the per-URL keys with SCAN (NOT SCARD: the account has no @set
# access, and the URLs are individual string keys anyway). "|| true":
# grep exits 1 when the namespace holds only the seed.
mapfile -t url_keys < <(rcli --scan --pattern "${VISITED_PREFIX}:*" | grep -vxF "$SEED_KEY" || true)
count=${#url_keys[@]}
echo "OK: '$VISITED_PREFIX:*' holds $count visited URL key(s) (one STRING key per URL, the seed marker excluded)"

# Legacy guard: the old design stored every visited URL in ONE SET key
# "crawler_visited_urls" (no colon). The current design never creates or
# reads it - flag it for a manual migration.
legacy=$(rcli EXISTS "$VISITED_PREFIX")
if [[ "$legacy" == "1" ]]; then
    echo "WARN: a legacy single-key SET '$VISITED_PREFIX' exists (the old design; the pipeline now uses per-URL keys '$VISITED_PREFIX:<url>'). Inspect and migrate it manually; this script never deletes keys." >&2
fi

# --- State report -------------------------------------------------------------------
echo
echo "Redis ${REDIS_HOST}:${REDIS_PORT} (db ${REDIS_DB}, user ${REDIS_USER:-default}):"
echo "  visited-URL keys ($VISITED_PREFIX:<url>): $count"
echo "  seed marker ($SEED_KEY): present"

echo "Done: Redis is ready."
