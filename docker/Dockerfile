FROM ubuntu:26.04

ARG USERNAME
ARG USER_ID
ARG GROUP_ID
ARG SSH_PASSWORD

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
    locales \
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
    fonts-dejavu \
    fonts-liberation \
    fonts-noto \
    fonts-noto-cjk \
    fonts-noto-color-emoji \
    librsvg2-common \
    libgdk-pixbuf2.0-bin \
    shared-mime-info \
    adwaita-icon-theme \
    bubblewrap \
    glycin-loaders \
    texlive-latex-base \
    texlive-latex-extra \
    texlive-fonts-recommended \
    texlive-science \
    latexmk \
    && apt-get clean

RUN chmod u+s /usr/bin/bwrap && \
    update-mime-database /usr/share/mime && \
    /usr/lib/x86_64-linux-gnu/gdk-pixbuf-2.0/gdk-pixbuf-query-loaders --update-cache && \
    gtk-update-icon-cache -f /usr/share/icons/Adwaita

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
    tldextract \
    fastapi \
    uvicorn \
    pandas \
    numpy \
    matplotlib \
    pydantic \
    pydantic-settings \
    pytest \
    pytest-asyncio \
    langchain \
    langchain-core \
    langchain-community \
    langchain-mcp-adapters \
    langchain-openai \
    langgraph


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


COPY start_chromium.sh /usr/local/bin/chromium
RUN chmod +x /usr/local/bin/chromium


# Add hardware acceleration in browser
RUN usermod -aG video,render "${USERNAME}"
  

#
# code-server
#

RUN curl -fsSL https://code-server.dev/install.sh | sh

# Pre-configure code-server password for the target user
RUN mkdir -p /home/${USERNAME}/.config/code-server && \
    printf "bind-addr: 0.0.0.0:8080\nauth: password\npassword: ${SSH_PASSWORD}\ncert: false\n" > /home/${USERNAME}/.config/code-server/config.yaml && \
    chown -R ${USERNAME}:${GROUP_ID} /home/${USERNAME}/.config

# Fix locale warnings in codeserver terminal
RUN sed -i 's/# en_US.UTF-8 UTF-8/en_US.UTF-8 UTF-8/' /etc/locale.gen && \
    locale-gen en_US.UTF-8

ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8

#
# Runtime account
#
 
USER ${USERNAME}
 
# Python
RUN code-server --install-extension ms-python.python
RUN code-server --install-extension ms-pyright.pyright
RUN code-server --install-extension charliermarsh.ruff

# LaTeX
RUN code-server --install-extension James-Yu.latex-workshop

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
# Open code (V2)
#
# The official installer (/v2/install and /install serve the same script)
# installs whatever the "latest" channel resolves to - nothing pins a major,
# so we assert at build time that the installed binary is 2.x and fail the
# build otherwise. The installer adds ~/.opencode/bin to $PATH in ~/.bashrc
# and creates the 'opencode2' legacy shim.
RUN set -eu; \
    curl -fsSL https://opencode.ai/v2/install -o /tmp/opencode-install.sh; \
    bash /tmp/opencode-install.sh; \
    rm -f /tmp/opencode-install.sh; \
    ver="$( "$HOME/.opencode/bin/opencode" --version | awk '{print $2}' | sed 's/^v//' )"; \
    case "$ver" in \
        2.*) : ;; \
        *) echo "ERROR: installed opencode v$ver, expected 2.x" >&2; exit 1 ;; \
    esac; \
    echo "Installed opencode v$ver"

RUN mkdir -p "/home/${USERNAME}/.bun-tmp" && \
    echo "export BUN_TMPDIR=/home/${USERNAME}/.bun-tmp" >> "/home/${USERNAME}/.bashrc" && \
    chown -R "${USERNAME}:${GROUP_ID}" "/home/${USERNAME}/.bun-tmp" "/home/${USERNAME}/.bashrc"


#
# Workdir sets
#

WORKDIR /storage

USER root

RUN cat << _EOF_ > /home/${USERNAME}/app.conf
{
    "transport": "stdio",
    "command": "/home/${USERNAME}/.local/bin/stealth-browser-mcp",
    "args": [],
    "env": {
        "DISPLAY": ":1",
        "STEALTH_BROWSER_EXECUTABLE": "/usr/local/bin/chromium",
        "USERNAME": "${USERNAME}",
        "SSH_PASSWORD": "${SSH_PASSWORD}"
    }
}
_EOF_

RUN chown -R ${USERNAME}:${GROUP_ID} /storage && \
    chown -R ${USERNAME}:${GROUP_ID} /home/${USERNAME}/app.conf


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
EXPOSE 8009

ENTRYPOINT ["/lib/systemd/systemd"]
