#!/usr/bin/env bash
# Push the raptor training kernel once the Kaggle GPU quota has actually refreshed.
#
# Scheduled to run after a quota reset rather than run immediately, because a kernel
# started without enough remaining quota is killed partway and loses the whole run. The
# quota check below is the point of the script: it refuses to push rather than start a
# ~7h job that cannot finish.
#
# Usage: launch_train_cycle.sh [min_hours_required]
set -euo pipefail

MIN_HOURS="${1:-7.5}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KERNEL_DIR="$REPO/kernels/train_raptor"
LOG="$REPO/experiments/launch_cycle.log"

exec >>"$LOG" 2>&1
echo "=== $(date -Is) launching from $KERNEL_DIR (needs ${MIN_HOURS}h) ==="

remaining="$(kaggle quota 2>/dev/null | awk '$1=="GPU" {gsub(/h/,"",$3); print $3}')"
if [[ -z "$remaining" ]]; then
    echo "ABORT: could not read GPU quota (kaggle CLI failed or output format changed)"
    exit 1
fi
echo "GPU quota remaining: ${remaining}h"

if ! awk -v r="$remaining" -v m="$MIN_HOURS" 'BEGIN { exit !(r >= m) }'; then
    echo "ABORT: only ${remaining}h remaining, need ${MIN_HOURS}h - not starting a run that cannot finish"
    exit 1
fi

# Never start a second run on top of a live one - that would burn the quota twice over
# and leave two kernels writing the same checkpoint name.
status="$(kaggle kernels status benadictinfanta/rsna-knee-train-raptor 2>&1 || true)"
if [[ "$status" == *RUNNING* || "$status" == *QUEUED* ]]; then
    echo "ABORT: a run is already in flight ($status)"
    exit 1
fi

kaggle kernels push -p "$KERNEL_DIR"
echo "pushed; status:"
sleep 20
kaggle kernels status benadictinfanta/rsna-knee-train-raptor
echo "=== $(date -Is) done ==="
