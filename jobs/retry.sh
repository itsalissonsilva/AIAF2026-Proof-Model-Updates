#!/usr/bin/env bash
# Run a job script; if it fails, restart it with smaller batches (finished work is skipped).
for scale in 4 2 1 1; do
  echo "attempt with batch scale $scale"
  PCMU_BATCH_SCALE=$scale python -P "$@" && exit 0
  echo "ERROR attempt failed, restarting"; sleep 20
done
exit 1
