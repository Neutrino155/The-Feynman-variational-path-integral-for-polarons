#!/bin/bash
PY=/home/brad/miniconda3/envs/jax/bin/python
for ab in "1 1" "1 2" "1 5" "3 1" "3 5" "5 1" "5 2" "5 5" "5.25 20" "6.5 20"; do
  set -- $ab; $PY -W ignore response.py 3 $1 $2 4 > logs/response_$1_$2.log 2>&1
done
echo RESP_DONE > logs/response_done
