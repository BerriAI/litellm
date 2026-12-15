#!/bin/bash
# usage: q-bursts.sh   Burst and Redis outage rounds on the Mac redact proxies, base (bm-redact-extra, 02108437a48) and
# head (hm-redact-extra, 3715f97a819): r1 both legs at once, r2 one leg at a time, base then head.
R=$HOME/rigs/lit11195/qa/r7/mac; B=bm-redact-extra; H=hm-redact-extra
bash $R/q-run.sh $B 21650 burst_r1 >> $R/q-$B/run-burst.log 2>&1 &
bash $R/q-run.sh $H 21640 burst_r1 >> $R/q-$H/run-burst.log 2>&1 &
wait
bash $R/q-run.sh $B 21650 burst_r2 >> $R/q-$B/run-burst.log 2>&1
bash $R/q-run.sh $H 21640 burst_r2 >> $R/q-$H/run-burst.log 2>&1
touch $R/q-bursts-done
