#!/bin/bash

set -e

# Upload environment variables

set -a
while IFS='=' read -r -d '' key val; do
    case "$key" in
        USERNAME|USER_ID|GROUP_ID|SSH_PASSWORD|PASSWORD) export "$key=$val" ;;
    esac
done < /proc/1/environ
set +a


service ssh start

if [ -n "${SSH_PASSWORD:-}" ]; then
    echo "${USERNAME}:${SSH_PASSWORD}" | sudo chpasswd
fi


#
# systemd
#

RUN_DIR="/tmp/runtime-${USERNAME}"
mkdir -p "${RUN_DIR}"
chown "${USERNAME}:${GROUP_ID}" "${RUN_DIR}"
chmod 700 "${RUN_DIR}"

su - "${USERNAME}" -c "export XDG_RUNTIME_DIR=${RUN_DIR} DBUS_SESSION_BUS_ADDRESS=unix:path=${RUN_DIR}/bus; /lib/systemd/systemd --user >/tmp/systemd-user.log 2>&1" &
sleep 2


#
# XFCE
#

mkdir -p /tmp/.ICE-unix /tmp/.X11-unix
chmod 1777 /tmp/.ICE-unix /tmp/.X11-unix

cat > /etc/X11/xorg.conf << _EOF_
Section "Device"
    Identifier  "AMD"
    Driver      "amdgpu"
    Option      "DRI" "3"
EndSection

Section "Monitor"
    Identifier "Monitor0"
    HorizSync 28-80
    VertRefresh 48-75
EndSection

Section "Screen"
    Identifier "Screen0"
    Device     "AMD"
    Monitor    "Monitor0"
    DefaultDepth 24

    SubSection "Display"
        Depth 24
        Modes "1920x1080"
    EndSubSection
EndSection

_EOF_

export DISPLAY=:1
Xorg :1 -config /etc/X11/xorg.conf -noreset -logfile /tmp/Xorg.log &
sleep 2
for i in $(seq 1 20); do
    xdpyinfo -display :1 >/dev/null 2>&1 && break
    sleep 1
done

su - "${USERNAME}" -c "DISPLAY=:1 XDG_RUNTIME_DIR=/tmp/runtime-${USERNAME} DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/runtime-${USERNAME}/bus dbus-run-session -- xfce4-session" &

sleep 2

x11vnc -display :1 -forever -shared -nopw -listen 0.0.0.0 &

su - ${USERNAME} -c "websockify --web=/usr/share/novnc 6080 localhost:5900 " &

su - ${USERNAME} -c "code-server --bind-addr 0.0.0.0:8080 --auth password /workspace " &

su - ${USERNAME} -c "cd /app && MONITOR_HOST=0.0.0.0 nohup python3 src/monitor_server.py >> /tmp/monitor.log 2>&1" &

tail -f /dev/null
