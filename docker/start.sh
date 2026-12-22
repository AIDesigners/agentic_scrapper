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

# BEGIN of Render Selection

write_xorg_amdgpu() {
    cat > /etc/X11/xorg.conf <<'_EOF_'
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
}

write_xorg_dummy() {
    cat > /etc/X11/xorg.conf <<'_EOF_'
Section "Device"
    Identifier  "DummyDevice"
    Driver      "dummy"
    VideoRam    256000
EndSection

Section "Monitor"
    Identifier  "DummyMonitor"
    HorizSync   28.0-80.0
    VertRefresh 48.0-75.0
EndSection

Section "Screen"
    Identifier   "DummyScreen"
    Device       "DummyDevice"
    Monitor      "DummyMonitor"
    DefaultDepth 24
    SubSection "Display"
        Depth 24
        Modes "1920x1080"
    EndSubSection
EndSection
_EOF_
}

wait_for_x11() {
    local pid="$1"
    for _ in $(seq 1 20); do
        if ! kill -0 "$pid" 2>/dev/null; then
            return 1
        fi
        if xdpyinfo -display :1 >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    return 1
}

export DISPLAY=:1
DISPLAY_MODE="software"
XORG_PID=""

if grep -qs '^DRIVER=amdgpu$' /sys/class/drm/card*/device/uevent 2>/dev/null \
   && [ -e /dev/dri/renderD128 ]; then
    echo "Detected amdgpu; attempting hardware Xorg on :1"
    write_xorg_amdgpu
    Xorg :1 -config /etc/X11/xorg.conf -noreset -logfile /tmp/Xorg.log &
    XORG_PID=$!
    if wait_for_x11 "$XORG_PID"; then
        DISPLAY_MODE="gpu"
    else
        echo "amdgpu Xorg failed on :1; falling back to dummy software rendering"
        kill "$XORG_PID" 2>/dev/null || true
        wait "$XORG_PID" 2>/dev/null || true
        XORG_PID=""
    fi
fi

if [ "$DISPLAY_MODE" != "gpu" ]; then
    write_xorg_dummy
    Xorg :1 -config /etc/X11/xorg.conf -noreset -logfile /tmp/Xorg.log &
    XORG_PID=$!
    wait_for_x11 "$XORG_PID"
fi

echo "$DISPLAY_MODE" > /run/display-mode
chmod 644 /run/display-mode

# END of Render Selection

su - "${USERNAME}" -c "DISPLAY=:1 XDG_RUNTIME_DIR=/tmp/runtime-${USERNAME} DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/runtime-${USERNAME}/bus dbus-run-session -- xfce4-session" &

sleep 2

x11vnc -display :1 -forever -shared -nopw -listen 0.0.0.0 &

su - ${USERNAME} -c "websockify --web=/usr/share/novnc 6080 localhost:5900 " &

su - ${USERNAME} -c "code-server --bind-addr 0.0.0.0:8080 --auth password /workspace " &

su - ${USERNAME} -c "cd /app && MONITOR_HOST=0.0.0.0 nohup python3 src/monitor_server.py >> /tmp/monitor.log 2>&1" &

tail -f /dev/null
