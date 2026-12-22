#!/usr/bin/env bash
set -euo pipefail

MODE="$(cat /run/display-mode 2>/dev/null || echo software)"

# Clean stale profile lock if a prior run crashed (optional; remove if multi-instance is used)
if [ "${CHROMIUM_CLEAR_LOCK:-0}" = "1" ]; then
    rm -f /chromium-profile/SingletonLock /chromium-profile/SingletonCookie /chromium-profile/SingletonSocket 2>/dev/null || true
fi

if [ "$MODE" = "gpu" ]; then
    exec google-chrome \
        --user-data-dir="/chromium-profile" \
        --use-gl=angle \
        --use-angle=vulkan \
        --enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan,VaapiVideoDecoder \
        --ignore-gpu-blocklist \
        --enable-gpu-rasterization \
        --enable-zero-copy \
        "$@"
else
    exec google-chrome \
        --user-data-dir="/chromium-profile" \
        --disable-gpu-sandbox \
        --use-gl=angle \
        --use-angle=swiftshader-webgl \
        --enable-unsafe-swiftshader \
        "$@"
fi

