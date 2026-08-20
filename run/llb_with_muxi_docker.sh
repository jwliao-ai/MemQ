#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MUXI_HOST="${LLB_DOCKER_SSH_HOST:-106.75.252.110}"
MUXI_PORT="${LLB_DOCKER_SSH_PORT:-44653}"
MUXI_KEY="${LLB_DOCKER_SSH_KEY:-/root/.ssh/muxi_api_tunnel_ed25519}"
PYTHON="${MEMRL2_PYTHON:-/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/memrl2/bin/python}"
DOCKER_TCP_HOST="${LLB_DOCKER_TCP_HOST:-127.0.0.1}"
DOCKER_TCP_PORT="${LLB_DOCKER_TCP_PORT:-23750}"
DOCKER_URL="tcp://${DOCKER_TCP_HOST}:${DOCKER_TCP_PORT}"
DOCKER_TUNNEL_LOCK="${LLB_DOCKER_TUNNEL_LOCK:-/tmp/memrl2_docker_tunnel.lock}"

docker_ping() {
  DOCKER_HOST="${DOCKER_URL}" "${PYTHON}" - <<'PY' >/dev/null 2>&1
import docker
client = docker.from_env(timeout=10)
assert client.ping()
PY
}

exec 9>"${DOCKER_TUNNEL_LOCK}"
flock -x 9
if ! docker_ping; then
  existing="$(ss -ltnp "sport = :${DOCKER_TCP_PORT}" 2>/dev/null | awk -F'pid=' 'NR>1 {split($2,a,","); print a[1]}' | sort -u || true)"
  if [ -n "${existing}" ]; then
    for pid in ${existing}; do
      kill "${pid}" 2>/dev/null || true
    done
  fi
  ssh \
    -i "${MUXI_KEY}" \
    -o BatchMode=yes \
    -o StrictHostKeyChecking=accept-new \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 \
    -o ControlMaster=no \
    -o ControlPath=none \
    -f -N \
    -L "${DOCKER_TCP_HOST}:${DOCKER_TCP_PORT}:/var/run/docker.sock" \
    -p "${MUXI_PORT}" \
    "root@${MUXI_HOST}"
fi
flock -u 9

if ! docker_ping; then
  echo "LLB Docker tunnel is unavailable at ${DOCKER_URL}" >&2
  exit 1
fi

DOCKER_HOST="${DOCKER_URL}" "${PYTHON}" - <<'PY'
import docker
client = docker.from_env(timeout=10)
client.images.get("local-os/default")
print("LLB Docker ready: local-os/default")
PY

cd "${ROOT}"
export DOCKER_HOST="${DOCKER_URL}"
export OS_INTERACTION_MAX_CONTAINERS="${OS_INTERACTION_MAX_CONTAINERS:-64}"
export OS_INTERACTION_DOCKER_LABEL_LIMIT="${OS_INTERACTION_DOCKER_LABEL_LIMIT:-${OS_INTERACTION_MAX_CONTAINERS}}"
export OS_INTERACTION_CREATE_RETRIES="${OS_INTERACTION_CREATE_RETRIES:-8}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON}" run/run_llb.py "$@"
