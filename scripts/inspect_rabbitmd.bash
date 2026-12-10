#!/bin/bash


docker exec -it rabbitmq rabbitmqctl list_queues \
    name messages_ready messages_unacknowledged consumers
