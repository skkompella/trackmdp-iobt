#!/usr/bin/env bash
# Does a 10x10 policy trained longer on one P recover more slowly after a switch?
# Branch run 1500 (10x10, one random 9-candidate/4-slot P, unseeded table) at two points
# onto the SAME new P (seed 5 = O4 with --matrix-seed 1), continuing training (weights +
# optimizer + KL coefficient restored, no restarts, no detector), standard settings:
#   1590  from iteration 630   (base_ckpt_96, 96.9%)     -- about as trained as a 700-iteration segment
#   1591  from iteration 2005  (agent_run1500_ppo, 98.9%) -- sustained training on one P
# >= 700 iterations then finish open episodes; eval 100 episodes every 10 iterations + iteration 0.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
P=$(cd ../port_original && pwd)
for spec in "1590 $P/base_ckpt_96" "1591 $P/agent_run1500_ppo"; do set -- $spec
  setsid nohup ../../track_mdp_env/bin/python ../../examples/training_grid_rect.py --run $1 \
    --nrows 10 --ncols 10 --iterations 700 --finish-episodes --eval-interval 10 --eval-episodes 100 \
    --max-ep-steps 0 --seed 1 --sensor-budget none \
    --matrices O4 --matrix-seed 1 --init-checkpoint $2 \
    > run$1.log 2>&1 < /dev/null &
  echo "$(date +%T) launched $1 from $2 (pid $!)"; sleep 20
done
