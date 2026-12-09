#!/usr/bin/env bash

set -e

export USERNAME=$(id -un)
export USER_ID=$(id -u)
export GROUP_ID=$(id -g)

echo "Detected:"
echo " USERNAME=${USERNAME}"
echo " USER_ID=${USER_ID}"
echo " GROUP_ID=${GROUP_ID}"
echo

read -s -p "SSH password for container user: " SSH_PASSWORD
echo

echo
echo "Verifying password..."

if ! su -c "true" "${USERNAME}" >/dev/null 2>&1 <<<"${SSH_PASSWORD}"; then
    echo "ERROR: password check failed"
exit 1
fi

echo "Password verified."
echo

export SSH_PASSWORD


docker compose ps
docker compose logs -f app
