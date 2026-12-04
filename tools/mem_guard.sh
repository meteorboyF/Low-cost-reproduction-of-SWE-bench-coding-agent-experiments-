#!/bin/bash
# Pause the driver with --tag $1 (default p1q) (SIGSTOP) when MemAvailable < LOW MB on two checks in a row; resume (SIGCONT) above HIGH MB.
# P1 is never touched. Log: runs/mem_guard.log
TAG=${1:-p1q}; LOG=$(dirname "$0")/../runs/mem_guard.log; LOW=700; HIGH=1500; low=0; paused=0
while pgrep -f "tag $TAG( |$)" >/dev/null; do
  avail=$(( $(grep MemAvailable /proc/meminfo | awk '{print $2}') / 1024 ))
  pid=$(pgrep -f "^[^ ]*python[0-9.]* [^ ]*run_taskmajor\.py .*--tag $TAG( |$)" | head -1)   # argv0 must be python, not a shell wrapper
  if [ "$avail" -lt "$LOW" ]; then low=$((low+1)); else low=0; fi
  if [ "$paused" = 0 ] && [ "$low" -ge 2 ] && [ -n "$pid" ]; then kill -STOP "$pid"; paused=1; echo "$(date '+%F %T') PAUSED $TAG (avail ${avail} MB)" >> $LOG; fi
  if [ "$paused" = 1 ] && [ "$avail" -gt "$HIGH" ] && [ -n "$pid" ]; then kill -CONT "$pid"; paused=0; echo "$(date '+%F %T') RESUMED $TAG (avail ${avail} MB)" >> $LOG; fi
  sleep 30
done
