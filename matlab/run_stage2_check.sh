#!/bin/bash
# The nerve stage with 120 derivative tokens at the front, in two token halves per head run as separate Octave
# processes, then merged. Parts already written are skipped; no part is started unless EST minutes remain before LIMIT.
# Usage: run_stage2_check.sh <limit min> <est min> <heads (comma list)>
# Paper: run_stage2_check.sh <limit> <est> 0001,0015
set -u
LIMIT=$1; EST=$2; HEADS=$3
NDER=120; NTOK=280; K=1
HERE=$(cd "$(dirname "$0")" && pwd)
AMT=${AMT_DIR:?set AMT_DIR to the AMT 1.6 folder}
RES=${RESULTS_DIR:-$HERE/../results}
IRS=$RES/stage2_sh/filters
OUT=$RES/stage2_sh/spectra_nder$NDER
PARTS=$OUT/parts
mkdir -p "$PARTS"
OCT="pkg load signal; save_default_options('-v7'); addpath('$HERE', '$AMT', '$AMT/modelstages', '$AMT/mex');"
jobs=()
for h in ${HEADS//,/ }; do
  [ -e "$(printf '%s/%s_%02d.mat' "$OUT" "$h" "$K")" ] && continue
  for p in A B; do [ -e "$PARTS/${h}_$p.mat" ] || jobs+=("$h:$p"); done
done
echo "${#jobs[@]} parts"
T0=$(date +%s)
lane() {
  local i
  for ((i = $1; i < ${#jobs[@]}; i += 2)); do
    (( $(date +%s) - T0 + EST * 60 > LIMIT * 60 )) && return
    local h=${jobs[i]%%:*} p=${jobs[i]##*:}
    if [ "$p" = A ]; then toks="[1:60, 121:200]"; else toks="[61:120, 201:280]"; fi
    octave --no-gui --quiet --eval "$OCT stage2_part('$IRS/$h.mat', $K, '$PARTS/${h}_$p.mat', $NTOK, $NDER, $toks)" \
      > /dev/null 2> "$PARTS/.err_${h}_$p" && rm -f "$PARTS/.err_${h}_$p"
    echo "$(date +%H:%M) $h $p $([ -e "$PARTS/${h}_$p.mat" ] && echo done || echo FAILED)"
  done
}
lane 0 & lane 1 & wait
for h in ${HEADS//,/ }; do
  f=$(printf '%s/%s_%02d.mat' "$OUT" "$h" "$K")
  if [ ! -e "$f" ] && [ -e "$PARTS/${h}_A.mat" ] && [ -e "$PARTS/${h}_B.mat" ]; then
    octave --no-gui --quiet --eval "$OCT stage2_merge({'$PARTS/${h}_A.mat', '$PARTS/${h}_B.mat'}, '$f')" \
      > /dev/null 2>&1
    echo "$(date +%H:%M) $h merged $([ -e "$f" ] && echo done || echo FAILED)"
  fi
done
