#!/bin/bash
# Turn python:3.10.14-slim-bookworm into the run image. The Dockerfile runs
# this at build time; a pod without a custom image runs it at boot.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"

# build-essential and git: packages without a wheel, the git requirements, and
# the git repository that the harness makes in the agent's sandbox.
# libgl1, libglib2.0-0: PyBullet rendering. rsync: copying logs back.
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  build-essential ca-certificates curl git libegl1 libgl1 libglib2.0-0 \
  openssh-server procps rsync tini
rm -rf /var/lib/apt/lists/*
# An image must not ship host keys. A running pod keeps its own: its SSH
# server is already serving them.
if [ "${KEEP_SSH_HOST_KEYS:-0}" != 1 ]; then
  rm -f /etc/ssh/ssh_host_*
fi

# --no-deps: the lock file is complete, and the cluster's set has version
# pairs that pip's resolver need not agree with.
pip install --no-cache-dir --no-deps --progress-bar off \
  "setuptools==80.10.2" "wheel==0.47.0"
pip install --no-cache-dir --no-deps --no-build-isolation --progress-bar off \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r "$here/requirements.lock"

# Claude Code refuses to bypass permissions as root, so runs use this user.
# "*" leaves the account without a password but open to key login.
id pred > /dev/null 2>&1 || useradd --create-home --shell /bin/bash --password '*' pred
mkdir -p /run/sshd /workspace
chown pred:pred /workspace
chmod 755 "$here" "$here"/*.sh
