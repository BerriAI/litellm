#!/bin/bash
# Scale: a second proxy instance per leg (2 workers each) on the leg's own database and Redis, then the sstress5.py mix
# alternating across both instances, and a 40-request spike across both.
cd /Users/yucheng/rigs/lit11195/stamp/qa5/rig || exit 1
PYC=/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa3r/clientvenv/bin/python
echo "== boot the second instance of each leg"
QA_CB_LIGHT=1 bash bootmany.sh "r-base-2 base 25413 25401 base_r" "r-head-2 head 25414 25402 head_r" 2>&1 | grep -E "ready on|exited|not ready|INCOMPLETE|litellm.__file__"
export LEGS_JSON='{"base": [25410, 25413], "head": [25411, 25414]}'
export RUNS_JSON='{"25410": "r-base", "25413": "r-base-2", "25411": "r-head", "25414": "r-head-2"}'
echo "== scale: two instances per leg, 2 rps per leg for 60 s"
perl -e 'alarm 600; exec @ARGV' $PYC -I sstress5.py sscale1 load 60 2
echo "== spike across both instances: 40 requests at once per leg"
perl -e 'alarm 600; exec @ARGV' $PYC -I sstress5.py sspike2 spike 0 40
