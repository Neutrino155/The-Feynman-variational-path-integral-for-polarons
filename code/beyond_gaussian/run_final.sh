#!/bin/bash
PY=/home/brad/miniconda3/envs/jax/bin/python
q() { gpu=$1; shift; for a in "$@"; do $PY final_eval.py $gpu $a > logs/final_$a.log 2>&1; done; }
q 0 3 12 & q 1 5 9 & q 3 7 &
wait; echo FINAL_DONE
