#!/usr/bin/env bash
# MAC control for the 1500 branch test: cold PPO from scratch on the same new P (seed 5 = O4,
# --matrix-seed 1). Shows how fast that P can be learned at all, to compare with the branches
# 1592 (1500 @630) and 1593 (1500 @2005). Same settings: standard, no restarts, no detector,
# >= 700 iterations then finish open episodes, eval 100 episodes every 20 iterations + iteration 0.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
nohup caffeinate -i ../../track_mdp_env/bin/python ../../examples/training_grid_rect.py --run 1594 \
  --nrows 10 --ncols 10 --iterations 700 --finish-episodes --eval-interval 20 --eval-episodes 100 \
  --max-ep-steps 0 --seed 1 --sensor-budget none --matrices O4 --matrix-seed 1 \
  > run1594.log 2>&1 < /dev/null &
echo "$(date +%T) launched 1594 (cold, seed-5 P) pid $!"
