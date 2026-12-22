#!/bin/bash
# Scale on the shadow path: a second proxy instance per leg (2 workers each) on the leg's own database and Redis,
# then /v1/responses traffic with a silent_model alternating across both instances, and a 40-request spike across
# both. The admin callback file of each instance is read for its events.
cd $HOME/rigs/lit11195/stamp/qa4/rig || exit 1
PYC=$SCRATCH/qa3r/clientvenv/bin/python
echo "== boot the second instance of each leg"
bash bootmany.sh "r-base-2 base R 25313 25201 base_r" "r-head-2 head R 25314 25202 head_r" 2>&1 | grep -E "ready on|exited|not ready|INCOMPLETE|litellm.__file__"
export LEGS_JSON='{"base": [25310, 25313], "head": [25311, 25314]}'
export RUNS_JSON='{"25310": "r-base", "25313": "r-base-2", "25311": "r-head", "25314": "r-head-2"}'
echo "== scale: two instances per leg, /v1/responses with a silent_model, 2 rps per leg for 60 s"
perl -e 'alarm 600; exec @ARGV' $PYC -I sstress.py sscale1 load 60 2 responses
echo "== spike across both instances: 40 /v1/responses requests at once per leg"
perl -e 'alarm 600; exec @ARGV' $PYC -I sstress.py sspike2 spike 0 40 responses
