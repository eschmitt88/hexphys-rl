#!/usr/bin/env bash
# Train every variant x seed, 3 at a time on the GPU. Each run logs to results/<run>_s<seed>/train.log.
set -u
cd "$(dirname "$0")/../.."
D=experiments/2026-12-02-gather-base-signals
SEEDS=${SEEDS:-"1 2"}
RUNS=${RUNS:-"own_base own_A own_AB team_base team_A team_AB"}
jobs_list=()
for s in $SEEDS; do for r in $RUNS; do jobs_list+=("$r:$s"); done; done
run_one() {
  local r=${1%%:*} s=${1##*:}
  mkdir -p $D/results/${r}_s$s
  .venv/bin/python -u -m hexgather.ppo --config $D/config.yaml --run $r --seed $s > $D/results/${r}_s$s/train.log 2>&1
  echo "$(date -u +%H:%M:%S) finished $r s$s: $(tail -1 $D/results/${r}_s$s/train.log | cut -c1-200)"
}
export -f run_one; export D
printf '%s\n' "${jobs_list[@]}" | xargs -P ${PAR:-3} -I{} bash -c 'run_one {}'
echo ALL DONE
