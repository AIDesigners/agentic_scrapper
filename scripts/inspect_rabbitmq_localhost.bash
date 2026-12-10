#!/usr/bin/env bash
#
# inspect_rabbitmq_localhost.bash - list the pipeline queues on the local
# broker via the management HTTP API (no rabbitmqadmin / docker needed;
# the same interface scripts/setup_rabbitmq.bash uses).
#
# Credentials: RABBITMQ_USER / RABBITMQ_PASS override, else the app.conf
# base pair (the broker's admin user - full access on vhost "/").
#
# Environment overrides (all optional):
#   RABBITMQ_HOST   (default: localhost)
#   RABBITMQ_PORT   (default: 15672 - management API port)
#   RABBITMQ_VHOST  (default: /)
#   RABBITMQ_USER   (default: app.conf env.USERNAME)
#   RABBITMQ_PASS   (default: app.conf env.SSH_PASSWORD)
#   APP_CONF_FILE   (default: ~/app.conf)
#
# To inspect a particular queue in detail (or pull messages out of it,
# requeued and not consumed):
#   curl -s -u "$RABBITMQ_USER:$RABBITMQ_PASS" \
#     "http://localhost:15672/api/queues/%2F/scrapper_json_queue" | python3 -m json.tool
#   curl -s -u "$RABBITMQ_USER:$RABBITMQ_PASS" \
#     "http://localhost:15672/api/queues/%2F/scrapper_json_queue/get?count=5&ackmode=ack_requeue_true&encodingtype=auto"

set -euo pipefail

RABBITMQ_HOST="${RABBITMQ_HOST:-localhost}"
RABBITMQ_PORT="${RABBITMQ_PORT:-15672}"
RABBITMQ_VHOST="${RABBITMQ_VHOST:-/}"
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
auth=(-u "${RABBITMQ_USER}:${RABBITMQ_PASS}")

curl -s "${auth[@]}" "$BASE/queues/${VHOST_ENC}" | python3 -c "
import json, sys
try:
    queues = json.load(sys.stdin)
except Exception:
    print('ERROR: no queue list (bad credentials / host / port?)', file=sys.stderr)
    sys.exit(1)
for q in queues:
    print(f'  {q[\"name\"]:<24} durable={str(q[\"durable\"]):<5} messages={q[\"messages\"]:<6} consumers={q[\"consumers\"]}')
"
