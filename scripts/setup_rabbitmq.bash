#!/usr/bin/env bash
#
# setup_rabbitmq.bash - Provision the pipeline's RabbitMQ queues.
#
# Declares the three durable queues the document pipeline exchanges
# messages through (idempotent: existing queues are left untouched):
#
#   crawler_json_queue  - crawler -> scrapper   (raw-HTML file references)
#   scrapper_json_queue - scrapper -> ragger    (processed stories)
#   monitor_json_queue  - all agents -> monitor (stage events)
#
# Both queues live on vhost "/" (the driver's default) and MUST be durable:
# the driver publishes with delivery_mode=PERSISTENT, and the broker rejects
# persistent messages addressed to a non-durable queue.
#
# Credentials: the broker is provisioned by docker-compose with
# RABBITMQ_DEFAULT_USER=${USERNAME} / RABBITMQ_DEFAULT_PASS=${SSH_PASSWORD},
# and the container Dockerfile writes exactly those two values into the
# per-user ~/app.conf (the "env" section) - so they are read from there
# (the same source of truth the agents use at connect time). Override with
# RABBIT_USER / RABBIT_PASS.
#
# Usage:
#   bash scripts/setup_rabbitmq.bash
#
# Environment overrides (all optional):
#   RABBITMQ_HOST      broker hostname     (default: rabbitmq)
#   RABBITMQ_MGMT_PORT management port     (default: 15672)
#   RABBITMQ_VHOST     vhost               (default: /)
#   RABBIT_USER        broker username     (default: app.conf env.USERNAME)
#   RABBIT_PASS        broker password     (default: app.conf env.SSH_PASSWORD)
#   APP_CONF_FILE      credentials file    (default: ~/app.conf)
#
# Exit codes: 0 = all queues ready, 1 = failure.

set -euo pipefail

RABBITMQ_HOST="${RABBITMQ_HOST:-rabbitmq}"
RABBITMQ_MGMT_PORT="${RABBITMQ_MGMT_PORT:-15672}"
RABBITMQ_VHOST="${RABBITMQ_VHOST:-/}"
APP_CONF_FILE="${APP_CONF_FILE:-$HOME/app.conf}"

# The vhost must be percent-encoded inside the URL path ("/" -> "%2F").
VHOST_ENC=$(python3 -c 'import urllib.parse, sys; print(urllib.parse.quote(sys.argv[1], safe=""))' "$RABBITMQ_VHOST")

# --- Credentials: RABBIT_USER / RABBIT_PASS override, else the app.conf ------
if [[ -z "${RABBIT_USER:-}" || -z "${RABBIT_PASS:-}" ]]; then
    if [[ ! -r "$APP_CONF_FILE" ]]; then
        echo "ERROR: no RABBIT_USER/RABBIT_PASS given and $APP_CONF_FILE is not readable." >&2
        exit 1
    fi
    read -r RABBIT_USER RABBIT_PASS < <(python3 - "$APP_CONF_FILE" <<'PY'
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

if [[ -z "$RABBIT_USER" || -z "$RABBIT_PASS" ]]; then
    echo "ERROR: could not resolve the broker credentials (set RABBIT_USER/RABBIT_PASS or fix $APP_CONF_FILE)." >&2
    exit 1
fi

BASE="http://${RABBITMQ_HOST}:${RABBITMQ_MGMT_PORT}/api"
auth=(-u "${RABBIT_USER}:${RABBIT_PASS}")

# --- Liveness + auth check ----------------------------------------------------
# A successful whoami is 204 No Content (or 200 with an empty body on some
# broker versions); anything else means the credentials / endpoint are wrong.
code=$(curl -s -o /dev/null -w '%{http_code}' "${auth[@]}" "$BASE/whoami")
if [[ "$code" != "204" && "$code" != "200" ]]; then
    echo "ERROR: cannot authenticate to the management API at ${BASE} (HTTP ${code})." >&2
    exit 1
fi
echo "OK: authenticated to ${RABBITMQ_HOST}:${RABBITMQ_MGMT_PORT} (vhost '$RABBITMQ_VHOST')"

# --- Queue provisioning (idempotent) -------------------------------------------
QUEUES=(crawler_json_queue scrapper_json_queue monitor_json_queue)
fail=0

for q in "${QUEUES[@]}"; do
    url="$BASE/queues/${VHOST_ENC}/${q}"
    code=$(curl -s -o /dev/null -w '%{http_code}' "${auth[@]}" "$url")
    if [[ "$code" == "200" ]]; then
        durable=$(curl -s "${auth[@]}" "$url" | python3 -c 'import json, sys; print(json.load(sys.stdin).get("durable"))')
        if [[ "$durable" != "True" ]]; then
            echo "ERROR: queue '$q' exists but is NOT durable (the driver publishes PERSISTENT messages). Delete it and re-run: DELETE $url" >&2
            fail=1
            continue
        fi
        echo "OK: queue '$q' already exists (durable)"
    elif [[ "$code" == "404" ]]; then
        resp=$(curl -s -w '\n%{http_code}' -X PUT "${auth[@]}" -H 'content-type: application/json' \
            -d '{"durable": true}' "$url")
        code=$(printf '%s' "$resp" | tail -n 1)
        if [[ "$code" != "201" ]]; then
            echo "ERROR: failed to declare queue '$q' (HTTP ${code}): $(printf '%s' "$resp" | head -n 1)" >&2
            fail=1
            continue
        fi
        echo "OK: queue '$q' created (durable)"
    else
        echo "ERROR: unexpected HTTP ${code} from GET $url" >&2
        fail=1
    fi
done

# --- Final state report ---------------------------------------------------------
echo
echo "Queues on ${RABBITMQ_HOST}:${RABBITMQ_MGMT_PORT} (vhost '$RABBITMQ_VHOST'):"
for q in "${QUEUES[@]}"; do
    curl -s "${auth[@]}" "$BASE/queues/${VHOST_ENC}/${q}" | python3 -c "
import json, sys
try:
    d = json.load(sys.stdin)
    print(f'  {d[\"name\"]:<20} durable={d[\"durable\"]}  messages={d[\"messages\"]}')
except Exception:
    print('  (queue not available)')
"
done

if [[ "$fail" -ne 0 ]]; then
    exit 1
fi
echo "Done: all pipeline queues are ready."
