#!/bin/bash
PY=/home/brad/miniconda3/envs/jax/bin/python
gpu=$1; shift
for a in "$@"; do
  $PY datagen.py $gpu $a 2 >> logs/chain_$gpu.log 2>&1
  python3 -W ignore fit_models.py >> logs/fit.log 2>&1
done
echo CHAIN_DONE >> logs/chain_$gpu.log
