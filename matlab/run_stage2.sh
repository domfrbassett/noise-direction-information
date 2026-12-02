#!/bin/bash
# The auditory-nerve stage on the SH field in GNU Octave, two processes in parallel. Jobs already written are
# skipped, and no job is started unless EST minutes remain before LIMIT.
# Usage: run_stage2.sh <nder> <limit min> <est min> <heads (comma list or all)> <directions (comma list of k or all)>
# Paper: run_stage2.sh 40 <limit> <est> 0001,0003,0005,0006,0015,0031 1,7  (front and 90 deg azimuth)
set -u
NDER=$1; LIMIT=$2; EST=$3; HEADS=$4; DIRS=$5
HERE=$(cd "$(dirname "$0")" && pwd)
AMT=${AMT_DIR:?set AMT_DIR to the AMT 1.6 folder}
RES=${RESULTS_DIR:-$HERE/../results}
IRS=$RES/stage2_sh/filters
OUT=$RES/stage2_sh/spectra_nder$NDER
mkdir -p "$OUT"
[ "$HEADS" = all ] && HEADS=$(ls "$IRS" | sed 's/\.mat$//' | paste -sd,)
[ "$DIRS" = all ] && DIRS=$(seq -s, 1 13)
OCT="pkg load signal; save_default_options('-v7'); addpath('$HERE', '$AMT', '$AMT/modelstages', '$AMT/mex');"
jobs=()
for h in ${HEADS//,/ }; do for k in ${DIRS//,/ }; do
  f=$(printf '%s/%s_%02d.mat' "$OUT" "$h" "$k"); [ -e "$f" ] || jobs+=("$h:$k")
done; done
echo "${#jobs[@]} jobs"
T0=$(date +%s)
lane() {
  local i
  for ((i = $1; i < ${#jobs[@]}; i += 2)); do
    (( $(date +%s) - T0 + EST * 60 > LIMIT * 60 )) && return
    local h=${jobs[i]%%:*} k=${jobs[i]##*:}
    local f; f=$(printf '%s/%s_%02d.mat' "$OUT" "$h" "$k")
    [ -e "$f" ] && continue
    octave --no-gui --quiet --eval "$OCT stage2_direction('$IRS/$h.mat', $k, '$f', $NDER + 160, $NDER)" \
      > /dev/null 2> "$OUT/.err_${h}_$k" && rm -f "$OUT/.err_${h}_$k"
    echo "$(date +%H:%M) $h $k $([ -e "$f" ] && echo done || echo FAILED)"
  done
}
lane 0 & lane 1 & wait
left=0
for j in "${jobs[@]}"; do
  h=${j%%:*} k=${j##*:}
  [ -e "$(printf '%s/%s_%02d.mat' "$OUT" "$h" "$k")" ] || left=$((left + 1))
done
echo "$left jobs left"
