#!/usr/bin/env bash
# MAC version of the 1500 branch test (runs on the M1 Max worker, ~1.6x faster than the Linux box).
# Same design as cmd.sh (1590/1591, stopped at iteration 240 on Linux and rerun here):
# branch run 1500 (10x10, one random P) at iteration 630 and 2005 onto the same NEW P
# (seed 5 = O4, --matrix-seed 1), continue training (weights + optimizer + KL restored,
# no restarts, no detector), standard settings, >= 700 iterations then finish open episodes,
# eval 100 episodes every 20 iterations + iteration 0.
#   1592  from iteration 630   (base_ckpt_96)
#   1593  from iteration 2005  (agent_run1500_ppo)
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
P=$(cd ../port_original && pwd)
for spec in "1592 $P/base_ckpt_96" "1593 $P/agent_run1500_ppo"; do set -- $spec
  nohup caffeinate -i ../../track_mdp_env/bin/python ../../examples/training_grid_rect.py --run $1 \
    --nrows 10 --ncols 10 --iterations 700 --finish-episodes --eval-interval 20 --eval-episodes 100 \
    --max-ep-steps 0 --seed 1 --sensor-budget none \
    --matrices O4 --matrix-seed 1 --init-checkpoint $2 \
    > run$1.log 2>&1 < /dev/null &
  echo "$(date +%T) launched $1 from $2 (pid $!)"; sleep 15
done
