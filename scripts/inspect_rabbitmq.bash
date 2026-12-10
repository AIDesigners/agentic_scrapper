#!/usr/bin/env bash
#
# inspect_rabbitmq.bash - list the pipeline queues from inside the broker
# container (run from the host of the docker-compose stack):
#
#   name, ready / unacknowledged messages and consumers of every queue.
#
# (No docker needed: scripts/inspect_rabbitmq_localhost.bash talks to the
# management API directly.)

set -euo pipefail

docker exec -it rabbitmq rabbitmqctl list_queues \
    name messages_ready messages_unacknowledged consumers
