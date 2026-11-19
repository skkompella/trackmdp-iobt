#!/usr/bin/env bash
# Thesis experiment, 10x10, run 3: CHANGE DETECTION + COLD RESTART (standard.md section 7).
# Identical to 1570 (no restart) and 1572 (warm restart): (P0,0) -> (P1,700) -> (P2,1400) ->
# (P3,2100), >= 2800 iterations then finish open episodes; P0-P3 = O0-O3 = seeds 1-4
# (--matrix-seed 1); standard settings. Starts COLD (no prior). Transition-stream detector
# (delta_F 0.01, 784 streams); on every alarm the algorithm is fully restarted (new networks,
# optimizer, KL coeff, rollout workers/envs) and keeps its fresh random initialisation.
# Waits for run 1572 (PID given as $1) to finish first.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 60; done
setsid nohup ../../track_mdp_env/bin/python ../../examples/training_grid_rect.py --run 1573 \
  --nrows 10 --ncols 10 --iterations 2800 --finish-episodes --eval-interval 10 --eval-episodes 100 \
  --max-ep-steps 0 --seed 1 --sensor-budget none \
  --matrices O0,O1,O2,O3 --matrix-seed 1 --switch-at 700,1400,2100 \
  --detector transition --delta-f 0.01 --restart cold \
  > run1573.log 2>&1 < /dev/null &
echo "$(date +%T) launched 1573 (10x10 cold restart) pid $!"
