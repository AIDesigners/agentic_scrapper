FROM ubuntu:26.04

ARG USERNAME
ARG USER_ID
ARG GROUP_ID

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    sudo \
    openssh-server \
    curl \
    wget \
    git \
    git-lfs \
    mc \
    screen \
    tmux \
    htop \
    nano \
    vim \
    build-essential \
    gcc \
    g++ \
    make \
    pkg-config \
    nodejs \
    npm \
    python3 \
    python3-pip \
    python3-dev \
    libpq-dev \
    postgresql-client \
    redis-tools \
    xfce4 \
    xfce4-goodies \
    xinit \
    xserver-xorg \
    xserver-xorg-core \
    xserver-xorg-video-amdgpu \
    xserver-xorg-video-dummy \
    x11vnc \
    novnc \
    websockify \
    mesa-utils \
    mesa-vulkan-drivers \
    vulkan-tools \
    wayland-protocols \
    dbus-x11 \
    mesa-utils \
    mesa-vulkan-drivers \
    vulkan-tools \
    fonts-dejavu \
    fonts-liberation \
    fonts-noto \
    fonts-noto-cjk \
    fonts-noto-color-emoji \
    && apt-get clean

#
# code-server
#

RUN curl -fsSL https://code-server.dev/install.sh | sh

#
# SSH setup
#

RUN mkdir -p /run/sshd

RUN echo "PasswordAuthentication yes" >> /etc/ssh/sshd_config && \
    echo "PermitRootLogin no" >> /etc/ssh/sshd_config

#
# Create matching host user
#

RUN groupadd -g ${GROUP_ID} ${USERNAME} && \
    useradd -l -u ${USER_ID} -g ${GROUP_ID} -m -s /bin/bash ${USERNAME} && \
    usermod -aG sudo ${USERNAME} && \
    echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} && \
    chmod 0440 /etc/sudoers.d/${USERNAME}

#
# Storage
#

RUN mkdir -p /app
RUN chown -R ${USERNAME}:${GROUP_ID} /app

RUN mkdir -p /chromium-profile
RUN chown -R ${USERNAME}:${GROUP_ID} /chromium-profile
RUN chmod 755 /chromium-profile

RUN mkdir -p /storage
RUN chown -R ${USERNAME}:${GROUP_ID} /storage

#
# Python packages
#

RUN python3 -m pip install \
    --break-system-packages \
    --ignore-installed \
    aio-pika \
    asyncpg \
    pgvector \
    redis \
    psycopg[binary] \
    httpx \
    pandas \
    pydantic \
    pydantic-settings \
    langchain \
    langchain-core \
    langchain-community \
    langchain-openai \
    langgraph

#
# XFCE
#

RUN mkdir -p /etc/xdg/autostart && \
    for app in xiccd light-locker xfce4-power-manager polkit-mate-authentication-agent-1; do \
        if [ -f "/etc/xdg/autostart/${app}.desktop" ]; then \
            echo "Hidden=true" >> "/etc/xdg/autostart/${app}.desktop"; \
        fi; \
    done

RUN mkdir -p /usr/share/xfce4/backdrops && \
    ln -sf /usr/share/backgrounds/xfce/xfce-shapes.svg /usr/share/xfce4/backdrops/xubuntu-wallpaper.png

#
# Browser
#

RUN wget -q \
    https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb && \
    apt-get update && \
    apt-get install -y ./google-chrome-stable_current_amd64.deb && \
    rm -f google-chrome-stable_current_amd64.deb


RUN cat > /usr/local/bin/chromium <<'EOF'
#!/bin/bash

exec google-chrome \
    --user-data-dir="/chromium-profile" \
    --use-gl=angle \
    --use-angle=vulkan \
    --enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan,VaapiVideoDecoder \
    --ignore-gpu-blocklist \
    --enable-gpu-rasterization \
    --enable-zero-copy \
    "$@"
EOF

RUN chmod +x /usr/local/bin/chromium

# Add hardware acceleration in browser
RUN usermod -aG video,render "${USERNAME}"
  
#
# Runtime account
#
 
USER ${USERNAME}
 
#
# MCP
#

RUN git clone https://github.com/vibheksoni/stealth-browser-mcp.git \
    /tmp/stealth-browser-mcp && \
    cd /tmp/stealth-browser-mcp && \
    python3 -m pip install \
        --break-system-packages \
        --ignore-installed \
        . && \
    rm -rf /tmp/stealth-browser-mcp


#
# Workdir sets
#

WORKDIR /storage

USER root

RUN chown -R ${USERNAME}:${GROUP_ID} /storage

COPY start.sh /usr/local/bin/start.sh
RUN chmod +x /usr/local/bin/start.sh

# Systemd unit that runs start.sh after boot
RUN cat <<'EOF' > /etc/systemd/system/container-start.service
[Unit]
Description=Container XFCE, VNC, and code-server startup
After=dbus.service ssh.service systemd-user-sessions.service
Wants=dbus.service ssh.service

[Service]
Type=simple
ExecStart=/usr/local/bin/start.sh
Restart=no

[Install]
WantedBy=multi-user.target
EOF

RUN systemctl enable container-start.service

EXPOSE 22
EXPOSE 8080
EXPOSE 5900
EXPOSE 6080

ENTRYPOINT ["/lib/systemd/systemd"]
