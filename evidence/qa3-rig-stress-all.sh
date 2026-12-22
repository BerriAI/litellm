#!/bin/bash
# Load, scale, and spike legs, both legs at once, each leg on its own Postgres database and Redis.
RIG=$HOME/rigs/lit11195/stamp/qa3/rig
PY=$SCRATCH/qa3r/clientvenv/bin/python
export RUNS_JSON='{"29310": "r-base", "29312": "r-base-2", "29311": "r-head", "29313": "r-head-2"}'
echo "== load: one instance per leg (2 workers), 3 rps per leg for 120 s"
LEGS_JSON='{"base": [29310], "head": [29311]}' "$PY" "$RIG/stress.py" load1 load 120 3
echo "== scale: two instances per leg (2 workers each) sharing the leg's database and Redis, 3 rps for 60 s"
LEGS_JSON='{"base": [29310, 29312], "head": [29311, 29313]}' "$PY" "$RIG/stress.py" scale1 load 60 3
echo "== spike: idle, then 60 requests at once per leg across both instances"
LEGS_JSON='{"base": [29310, 29312], "head": [29311, 29313]}' "$PY" "$RIG/stress.py" spike1 spike 0 60
