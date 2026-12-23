#!/bin/bash
# Main process of the pod: serve SSH, wait for the launcher's files, run one
# seed, keep the pod until the logs are collected, then exit.
#
# The launcher creates the pod with restarts NEVER and terminateOnExit, so
# every exit from this script deletes the pod, whatever the exit code and even
# when the launcher is gone. Each wait below has a limit for the same reason.
#
# A pod started by hand in the console (launch.py --backend manual) differs:
# its main process is the SSH server from the start command, so this script
# runs beside it (SSHD_RUNNING=1), and an exit does not end the pod. There it
# deletes the pod itself at the end (SELF_DELETE=1), and the Claude token comes
# over SSH in $JOB/claude_token instead of from a Runpod secret.
#
# Environment: PUBLIC_KEY, WORK_DIR, MAX_RUN_SECONDS, SETUP_SECONDS,
# COLLECT_SECONDS, CLAUDE_CODE_OAUTH_TOKEN, PREDICATORS_CLAUDE_ACCOUNT,
# SSHD_RUNNING, SELF_DELETE.
set -u
: "${PUBLIC_KEY:?}" "${WORK_DIR:?}" "${MAX_RUN_SECONDS:?}"
JOB=/run/job

say() { echo "[pod $(date -u +%H:%M:%S)] $*"; }

# wait_for FILE SECONDS
wait_for() {
  local end=$((SECONDS + $2))
  until [ -e "$1" ]; do
    [ "$SECONDS" -lt "$end" ] || return 1
    sleep 2
  done
}

install -d -o pred -g pred "$JOB"
install -d -o pred -g pred "$WORK_DIR" || exit 1
install -d -m 700 -o pred -g pred /home/pred/.ssh
printf '%s\n' "$PUBLIC_KEY" > /home/pred/.ssh/authorized_keys
chown pred:pred /home/pred/.ssh/authorized_keys
chmod 600 /home/pred/.ssh/authorized_keys
finish() {
  if [ "${SELF_DELETE:-0}" = 1 ]; then
    say "deleting this pod"
    /opt/runpod/self_delete.sh
  fi
  exit "$1"
}

if [ "${SSHD_RUNNING:-0}" != 1 ]; then
  ssh-keygen -A > /dev/null
  /usr/sbin/sshd -o PasswordAuthentication=no -o PermitRootLogin=no || exit 1
fi
say "waiting for the code"
if ! wait_for "$JOB/go" "${SETUP_SECONDS:-1800}"; then
  say "no code arrived; giving up"
  finish 1
fi

# The Claude accounts to use, in order. The launcher leaves one token file for
# each in $JOB/tokens, named <order>_<account>; a pod started by hand has one
# file, $JOB/claude_token; a Runpod secret arrives in the environment. The
# files are read into memory and deleted before the run starts.
accounts=()
tokens=()
if [ -d "$JOB/tokens" ]; then
  for file in "$JOB/tokens"/*; do
    [ -f "$file" ] || continue
    name=$(basename "$file")
    accounts+=("${name#*_}")
    tokens+=("$(cat "$file")")
  done
  rm -rf "$JOB/tokens"
elif [ -f "$JOB/claude_token" ]; then
  accounts+=("${PREDICATORS_CLAUDE_ACCOUNT:-}")
  tokens+=("$(cat "$JOB/claude_token")")
  rm -f "$JOB/claude_token"
fi
if [ "${#tokens[@]}" = 0 ]; then
  accounts+=("${PREDICATORS_CLAUDE_ACCOUNT:-}")
  tokens+=("${CLAUDE_CODE_OAUTH_TOKEN:-}")
fi

# A clean environment: the agent must not see the pod's Runpod API key.
# Exit code 75 says that the Claude account hit its usage limit. The run then
# starts again on the next account, and a run with --auto_resume goes on from
# its last checkpoint. After the last account, 75 is the result.
say "run starts, limit ${MAX_RUN_SECONDS}s"
start=$SECONDS
rc=75
for index in "${!tokens[@]}"; do
  left=$((MAX_RUN_SECONDS - (SECONDS - start)))
  [ "$left" -gt 60 ] || { rc=124; break; }
  say "using Claude account '${accounts[$index]}'"
  timeout --kill-after=60 "$left" \
    setpriv --reuid pred --regid pred --init-groups \
    env -i HOME=/home/pred USER=pred SHELL=/bin/bash LANG=C.UTF-8 \
      PATH="$PATH" WORK_DIR="$WORK_DIR" \
      CLAUDE_CODE_OAUTH_TOKEN="${tokens[$index]}" \
      PREDICATORS_CLAUDE_ACCOUNT="${accounts[$index]}" \
      /opt/runpod/run_seed.sh
  rc=$?
  [ "$rc" = 75 ] || break
  say "account '${accounts[$index]}' hit its usage limit"
done
say "run ended with exit code $rc after $((SECONDS - start))s"
# Write then rename, so that the launcher never reads half a file.
echo "$rc $((SECONDS - start))" > "$JOB/result.tmp"
mv "$JOB/result.tmp" "$JOB/result"
cp "$JOB/result" "$WORK_DIR/result" || true

wait_for "$JOB/collected" "${COLLECT_SECONDS:-7200}" \
  || say "the logs were not collected in time"
finish "$rc"
