#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# clean_rabbitmq.sh - purge messages from a pipeline queue for a fresh start.
#
# Drops all messages sitting in the given queue so a new run starts with
# an empty queue. The queue definition itself is KEPT (the agents never
# declare queues - they must already exist on the broker; see
# scripts/setup_rabbitmq.bash / docker/init_rabbitmq.sh).
# Uses the RabbitMQ management HTTP API (the same interface
# setup_rabbitmq.bash uses - no rabbitmqadmin binary needed).
#
# NOTE: the management API mirrors queue state with a delay of a few
# seconds, so the post-purge count is polled (up to 15 s) until it settles
# to 0 instead of being trusted on a single read.
#
# Credentials: RABBITMQ_USER / RABBITMQ_PASS override, else the app.conf
# base pair (the broker's admin user - full access on vhost "/"; the same
# source of truth the agents use at connect time).
#
# Defaults are overridable via environment variables:
#   RABBITMQ_HOST   (default: rabbitmq - the docker-compose service; use
#                    localhost from the host of the compose stack)
#   RABBITMQ_PORT   (default: 15672 - management API port, NOT 5672 AMQP)
#   RABBITMQ_VHOST  (default: /)
#   RABBITMQ_USER   (default: app.conf env.USERNAME)
#   RABBITMQ_PASS   (default: app.conf env.SSH_PASSWORD)
#   RABBITMQ_QUEUE  (default: crawler_json_queue - see crawler wiring)
#   APP_CONF_FILE   (default: ~/app.conf)
#
# Usage:
#   ./scripts/clean_rabbitmq.sh
#   RABBITMQ_QUEUE=scrapper_json_queue ./scripts/clean_rabbitmq.sh
# ---------------------------------------------------------------------------
set -euo pipefail

RABBITMQ_HOST="${RABBITMQ_HOST:-rabbitmq}"
RABBITMQ_PORT="${RABBITMQ_PORT:-15672}"
RABBITMQ_VHOST="${RABBITMQ_VHOST:-/}"
RABBITMQ_QUEUE="${RABBITMQ_QUEUE:-crawler_json_queue}"
APP_CONF_FILE="${APP_CONF_FILE:-$HOME/app.conf}"

# The vhost must be percent-encoded inside the URL path ("/" -> "%2F").
VHOST_ENC=$(python3 -c 'import urllib.parse, sys; print(urllib.parse.quote(sys.argv[1], safe=""))' "$RABBITMQ_VHOST")

# --- Credentials: RABBITMQ_USER / RABBITMQ_PASS override, else app.conf -------
if [[ -z "${RABBITMQ_USER:-}" || -z "${RABBITMQ_PASS:-}" ]]; then
    read -r RABBITMQ_USER RABBITMQ_PASS < <(python3 - "$APP_CONF_FILE" <<'PY'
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
fi

if [[ -z "$RABBITMQ_USER" || -z "$RABBITMQ_PASS" ]]; then
    echo "ERROR: could not resolve the broker credentials (set RABBITMQ_USER/RABBITMQ_PASS or fix $APP_CONF_FILE)." >&2
    exit 1
fi

BASE="http://${RABBITMQ_HOST}:${RABBITMQ_PORT}/api"
QUEUE_URL="$BASE/queues/${VHOST_ENC}/${RABBITMQ_QUEUE}"
auth=(-u "${RABBITMQ_USER}:${RABBITMQ_PASS}")

queue_messages() {
    curl -s "${auth[@]}" "$QUEUE_URL" | python3 -c '
import json, sys
try:
    print(json.load(sys.stdin).get("messages", ""))
except Exception:
    pass
'
}

# --- Liveness + auth + queue existence ----------------------------------------
code=$(curl -s -o /dev/null -w '%{http_code}' "${auth[@]}" "$QUEUE_URL")
if [[ "$code" == "404" ]]; then
    echo "ERROR: queue '${RABBITMQ_QUEUE}' not found in vhost '${RABBITMQ_VHOST}' on ${RABBITMQ_HOST}:${RABBITMQ_PORT}" >&2
    exit 1
elif [[ "$code" != "200" ]]; then
    echo "ERROR: cannot reach the queue (HTTP ${code}) at ${QUEUE_URL} (check the credentials / host / port)" >&2
    exit 1
fi

before="$(queue_messages)"

# --- Purge ----------------------------------------------------------------------
code=$(curl -s -o /dev/null -w '%{http_code}' -X DELETE "${auth[@]}" "$QUEUE_URL/contents")
if [[ "$code" != "204" && "$code" != "200" ]]; then
    echo "ERROR: purge failed (HTTP ${code}) for queue '${RABBITMQ_QUEUE}'" >&2
    exit 1
fi

# Poll until the (lagging) management API settles on 0 messages.
after=""
for _ in $(seq 1 15); do
    after="$(queue_messages)"
    if [[ "$after" == "0" ]]; then
        break
    fi
    sleep 1
done

if [[ "$after" != "0" ]]; then
    echo "ERROR: queue '${RABBITMQ_QUEUE}' still reports ${after:-unknown} messages after purge" >&2
    exit 1
fi

echo "RabbitMQ ${RABBITMQ_HOST}:${RABBITMQ_PORT} vhost=${RABBITMQ_VHOST} queue=${RABBITMQ_QUEUE}: messages ${before} -> ${after}"
