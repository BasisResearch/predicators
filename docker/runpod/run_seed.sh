#!/bin/bash
# Run the command that the launcher left in $WORK_DIR/command.sh, as user pred.
set -u
cd "$WORK_DIR/repo" || exit 1
mkdir -p "$WORK_DIR/logs" "$WORK_DIR/claude"
export PYTHONHASHSEED=0 PYTHONPATH="$WORK_DIR/repo" PYTHONUNBUFFERED=1
# Claude's session transcripts: a resumed run needs them next to its logs.
export CLAUDE_CONFIG_DIR="$WORK_DIR/claude"
export PREDICATORS_CLAUDE_LIMIT_DIR="$WORK_DIR/claude-limits"
bash "$WORK_DIR/command.sh" >> "$WORK_DIR/logs/console.log" 2>&1
