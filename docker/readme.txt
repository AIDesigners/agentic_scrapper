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

