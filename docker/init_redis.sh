#!/usr/bin/env bash
set -euo pipefail

DEFAULT_PASS="${1:-}"
PRIMARY_USER="${2:-}"
PRIMARY_PASS="${3:-}"
shift 3

if [[ -z "$DEFAULT_PASS" || -z "$PRIMARY_USER" || -z "$PRIMARY_PASS" ]]; then
  echo "Usage: $0 <default_pass> <primary_user> <primary_pass> [redis-server args...]" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Flexible DB / namespace & user definitions (edit here to add more)
# Format per DB entry: "<prefix_name>:<seed_key>:<seed_value>"
# Format per extra user: "<username>|<password>|<key_patterns>|<acl_commands>"
# ---------------------------------------------------------------------------
DB_NAMESPACES=(
  "crawler_visited_urls:__init__:1"
)

EXTRA_USERS=(
  "${PRIMARY_USER}|${PRIMARY_PASS}|~crawler_visited_urls:*|+@string +@connection +ping +exists +del +expire +ttl +scan"
)
# ---------------------------------------------------------------------------

rm -f /data/.init_done

# Start redis-server with the command arguments passed from docker-compose.yaml
"$@" &
REDIS_PID=$!

# Wait until Redis accepts default user authentication
until REDISCLI_AUTH="$DEFAULT_PASS" redis-cli ping >/dev/null 2>&1; do
  sleep 0.2
done

# Configure each defined user via ACL SETUSER
for entry in "${EXTRA_USERS[@]}"; do
  IFS='|' read -r u_name u_pass u_keys u_cmds <<< "$entry"
  # shellcheck disable=SC2086
  REDISCLI_AUTH="$DEFAULT_PASS" redis-cli ACL SETUSER "$u_name" \
    on \
    ">$u_pass" \
    $u_keys \
    $u_cmds >/dev/null
done

# Seed initial string keys for each configured DB/namespace using the primary user
for db_entry in "${DB_NAMESPACES[@]}"; do
  IFS=':' read -r db_name seed_key seed_val <<< "$db_entry"
  REDISCLI_AUTH="$PRIMARY_PASS" redis-cli --user "$PRIMARY_USER" \
    SET "${db_name}:${seed_key}" "$seed_val" NX >/dev/null
done

touch /data/.init_done
wait "$REDIS_PID"
