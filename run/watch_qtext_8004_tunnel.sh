#!/usr/bin/env bash
set -u

KEY="/root/.ssh/muxi_api_tunnel_ed25519"
HOST="106.75.252.110"
PORT="43316"
LOCAL_PORT="8004"

while true; do
  if ! ss -ltn "sport = :${LOCAL_PORT}" 2>/dev/null | grep -q LISTEN; then
    ssh \
      -i "${KEY}" \
      -o BatchMode=yes \
      -o StrictHostKeyChecking=accept-new \
      -o ExitOnForwardFailure=yes \
      -o ServerAliveInterval=30 \
      -o ServerAliveCountMax=3 \
      -f -N \
      -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:8000" \
      -p "${PORT}" \
      "root@${HOST}" || true
  fi
  sleep 15
done
