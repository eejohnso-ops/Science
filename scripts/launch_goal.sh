#!/usr/bin/env bash
# Launch a scored loop run with a COMPLETION MARKER (event pattern, 2026-12-20:
# Night-11 sat finished for ~25 min because status came from timed check-backs).
#
#   scripts/launch_goal.sh goals/<name> [extra persist.py args...]
#
# Writes goals/<name>/run.done (exit code + UTC time) the moment persist exits,
# so any watcher - a human, the loop monitor, or an OpenCode automation whose
# Code action checks the marker with no model each cycle and sends the closeout
# prompt EXACTLY ONCE (done:true) - reacts at the event, not on a guess.
# The OpenCode automation system has no inbound webhook, so marker + short
# interval no-model poll is the push-equivalent; the local server port exposes
# only the web app, no stable REST (probed 2026-12-20).
#
# Corrected launch discipline (correction 18): with stdbuf the REAL persist
# pid is a grandchild; the wrapper records it by walking the child tree.
set -euo pipefail
goal="${1:?usage: launch_goal.sh goals/<name> [extra persist args...]}"; shift
cd ~/Projects/Science
setsid nohup bash -c "
  nice -n 19 stdbuf -oL python3 ~/Projects/loop-kit/persist.py --goal '$goal'/goal.json \"\$@\" > '$goal'/run.log 2>&1
  rc=\$?
  printf 'rc=%s at=%s\n' \"\$rc\" \"\$(date -u +%FT%TZ)\" > '$goal'/run.done
" _ "$@" &
WP=$!
sleep 5
# find the real persist python pid for kill discipline
PPID_LIST=$(pgrep -f "persist.py --goal $goal/goal.json" || true)
echo "launcher pid $WP"
echo "persist pids: $PPID_LIST   (kill THESE, not the stdbuf wrapper)"
echo "done marker: $goal/run.done when the run exits"
