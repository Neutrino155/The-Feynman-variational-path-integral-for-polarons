#!/bin/bash
PY=/home/brad/miniconda3/envs/jax/bin/python
gpu=$1; shift
for ab in "$@"; do set -- $(echo $ab | tr , ' '); $PY -W ignore charfn.py $gpu $1 $2 >> logs/charfn_$gpu.log 2>&1; done
echo CHARFN_DONE >> logs/charfn_$gpu.log
