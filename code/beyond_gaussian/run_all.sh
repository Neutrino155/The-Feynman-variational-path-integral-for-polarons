#!/bin/bash
# three GPU queues
PY=/home/brad/miniconda3/envs/jax/bin/python
q() { gpu=$1; shift; for job in "$@"; do set -- $job; $PY optimise.py $gpu $1 $2 > logs/opt_$2_$1.log 2>&1; done; }
q 0 "3 linear" "3 rational" "3 rbf" "9 linear" "9 rational" &
q 1 "5 linear" "5 rational" "5 rbf" "12 linear" "12 rational" &
q 3 "7 linear" "7 rational" "7 rbf" "9 rbf" "12 rbf" &
wait
echo ALL_DONE
