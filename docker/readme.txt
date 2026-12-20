We are building a modular architecture:

┌──────────────────────┐
│ App Container        │
│                      │
│ XFCE                 │
│ Chromium             │
│ code-server          │
│ Python               │
│ PyTorch              │
│ LangGraph            │
│ stealth-browser-mcp  │
└──────────┬───────────┘
           │
           ├──── postgres:5432
           │
           ├──── redis:6379
           │
           └──── rabbitmq:5672

┌──────────────────────┐
│ PostgreSQL+pgvector  │
└──────────────────────┘

┌──────────────────────┐
│ Redis                │
└──────────────────────┘

┌──────────────────────┐
│ RabbitMQ             │
└──────────────────────┘

The planned layoff is:
llm-platform/
│
├── docker-compose.yml
│
├── build.sh
├── up.sh
├── down.sh
│
├── app/
│   ├── Dockerfile
│   └── start.sh
│
├── workspace/
├── chromium-profile/
│
├── postgres-data/
├── redis-data/
└── rabbitmq-data/


Commands:

chmod +x ./docker_build.bash
./docker_build.bash

chmod +x ./docker_up.bash
./docker_up.bash

chmod +x ./docker_down.bash
./docker_down.bash


VNC connection:
diagnostic: docker exec -it -u ayakovenko app env DISPLAY=:1 xfce4-session
in terminal: ssh -N -J ayakovenko@ssh.ifowonco.com -L 6080:127.0.0.1:6080 ayakovenko@janus
in browser:  http://localhost:6080/vnc.html

Code server
in terminal: ssh -N -J ayakovenko@ssh.ifowonco.com -L 8080:127.0.0.1:8080 ayakovenko@janus

if you are on MAC, use this command:
ssh -N -p 26 -J ayakovenko@ssh.ifowonco.com -L 8080:127.0.0.1:8080  ayakovenko@janus

in browser:  http://localhost:8080
Monitor
in terminal: ssh -N -J ayakovenko@ssh.ifowonco.com -L 8009:127.0.0.1:8009 ayakovenko@janus
in browser:  http://localhost:8009


/home/${USERNAME}/app.conf
{
    "transport": "stdio",
    "command": "/home/ayakovenko/.local/bin/stealth-browser-mcp",
    "args": [],
    "env": {
        "DISPLAY": ":1",
        "STEALTH_BROWSER_EXECUTABLE": "/usr/local/bin/chromium",
        "USERNAME": "ayakovenko",
        "SSH_PASSWORD": "******Y"
    }
}

def read_app_conf(filename : str = "~/app.conf") -> Tuple[ str, str ] :
    ...
    return (USERNAME, SSH_PASSWORD)


############################
## RABBITMQ CONFIGURATION ##
############################


QUEUES:
crawler_json_queue
scrapper_json_queue
monitor_json_queue

USERS:

username: "${USERNAME}_crawler"
password: "${SSH_PASSWORD}_crawler"
read: none
write: crawler_json_queue, monitor_json_queue

username: "${USERNAME}_scrapper"
password: "${SSH_PASSWORD}_scrapper"
read: crawler_json_queue
write: scrapper_json_queue, monitor_json_queue

username: "${USERNAME}_ragger"
password: "${SSH_PASSWORD}_ragger"
read: scrapper_json_queue
write: monitor_json_queue

username: "${USERNAME}_monitor"
password: "${SSH_PASSWORD}_monitor"
read: monitor_json_queue
write: none


############################
## PRODUCTION PROCESSES   ##
############################

The production pipeline runs as four permanent processes. Every agent is
launched with -n -1; the driver then HANGS on its read queue (a true
AMQP consumer - the broker's push consumer wakes the receive the moment
a message arrives, no polling of the queue) instead of ending when the
queue drains. A finite budget (-n N, N > 0) processes at most N messages
and terminates when the budget is spent or the queue drains; the
DEBUG/readonly test mode stays finite too and never blocks on the queue.

# 1. The crawler cycle (src/crawler/run_crawler): relaunches the crawler
#    agent with -n -1 (unlimited pages per run) and sleeps 10 minutes
#    between the runs (a transient failure of a run is logged and the
#    cycle continues). -n is REQUIRED: a positive integer (exactly N
#    runs, then stop) or -1 (run forever):
cd /app && ./src/crawler/run_crawler -n -1

# 2. The scrapper (permanent): hangs on crawler_json_queue:
cd /app && python3 src/scrapper/scrapper_agent.py -n -1

# 3. The ingester (permanent): hangs on scrapper_json_queue:
cd /app && python3 src/rolling_ragger/ingester_rag.py -n -1

# 4. The monitor (permanent, the dashboard on :8009): hangs on
#    monitor_json_queue; its 60s idle tick re-renders the charts for an
#    active viewer and runs the eviction / snapshot-due check:
cd /app && MONITOR_HOST=0.0.0.0 python3 src/monitor_server.py

Stopping: SIGINT / SIGTERM on any of them - the in-flight message stays
unacknowledged at the broker and is requeued (no story is lost); the
broker itself outlives the workers (a dead channel / connection is
reconnected transparently, the push consumer is re-registered, the wait
continues - the local liveness gate is RABBIT_IDLE_CHECK_S, default 30s).


Git merging commands:
git fetch origin
git switch main
git merge --ff-only origin/main

Either:
git branch -d your-branch
Or:
git switch other-branch
git rebase main

Note:
git log --oneline --grap

