#!/usr/bin/env bash
set -euo pipefail

USERNAME="${1:-${RABBITMQ_DEFAULT_USER:-}}"
PASSWORD="${2:-${RABBITMQ_DEFAULT_PASS:-}}"

if [[ -z "$USERNAME" || -z "$PASSWORD" ]]; then
  echo "Usage: $0 <username> <password>" >&2
  exit 1
fi

rm -f /var/lib/rabbitmq/.init_done

# Start RabbitMQ detached so we can configure it without wiping existing data
rabbitmq-server -detached

# Wait for the broker node to become ready
PID_FILE="/var/lib/rabbitmq/mnesia/rabbit@${HOSTNAME}.pid"
rabbitmqctl wait --timeout 60 "$PID_FILE"

upsert_user() {
  local user="$1"
  local pass="$2"
  local tag="$3"
  local conf="$4"
  local write="$5"
  local read="$6"

  if rabbitmqctl list_users -q | awk '{print $1}' | grep -qx "$user"; then
    rabbitmqctl change_password "$user" "$pass"
  else
    rabbitmqctl add_user "$user" "$pass"
  fi

  if [[ -n "$tag" ]]; then
    rabbitmqctl set_user_tags "$user" "$tag"
  else
    rabbitmqctl set_user_tags "$user"
  fi

  rabbitmqctl set_permissions -p / "$user" "$conf" "$write" "$read"
}

# Admin user (management UI + declaring queues)
upsert_user "$USERNAME" "$PASSWORD" "administrator" ".*" ".*" ".*"

# Service users (strict read/write scopes; amq.default allowed for direct queue publishing)
upsert_user "${USERNAME}_crawler"  "${PASSWORD}_crawler"  "" "^$" "^(amq\.default|crawler_json_queue|monitor_json_queue)$"  "^$"
upsert_user "${USERNAME}_scrapper" "${PASSWORD}_scrapper" "" "^$" "^(amq\.default|scrapper_json_queue|monitor_json_queue)$" "^crawler_json_queue$"
upsert_user "${USERNAME}_ragger"   "${PASSWORD}_ragger"   "" "^$" "^(amq\.default|monitor_json_queue)$"                     "^scrapper_json_queue$"
upsert_user "${USERNAME}_monitor"  "${PASSWORD}_monitor"  "" "^$" "^$"                                                       "^monitor_json_queue$"

# Declare durable queues (idempotent: leaves existing queues and messages untouched)
for queue in crawler_json_queue scrapper_json_queue monitor_json_queue; do
  rabbitmqadmin --username "$USERNAME" --password "$PASSWORD" queues declare \
    --name "$queue" \
    --type "classic" \
    --durable true
done

# Signal to Docker healthcheck / dependent services that setup is complete
touch /var/lib/rabbitmq/.init_done

# Hand PID 1 cleanly back to RabbitMQ in the foreground
rabbitmqctl stop
exec rabbitmq-server
