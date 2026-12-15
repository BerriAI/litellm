#!/bin/bash
# usage: bursts_h7.sh   Burst and Redis outage rounds on the base redact proxy and the redact proxy at 42328b3db15:
# r1 to r3 with both legs at once, r4 one leg at a time base then head, r5 head then base. Each round is burst.py run
# under the name burst_rN. Touches /tmp/lit11195-qa-bursts-h7-done at the end.
R=/tmp/lit11195-qa-run.sh; B=b6-redact-main; H=h7-redact-main
for n in 1 2 3 4 5; do cp /tmp/lit11195-qa-burst.py /tmp/lit11195-qa-burst_r$n.py; done
for d in burst_r1 burst_r2 burst_r3; do
  bash $R $B 21600 $d >> /tmp/lit11195-qa-$B/run-burst-h7.log 2>&1 &
  bash $R $H 21630 $d >> /tmp/lit11195-qa-$H/run-burst-h7.log 2>&1 &
  wait
done
bash $R $B 21600 burst_r4 >> /tmp/lit11195-qa-$B/run-burst-h7.log 2>&1
bash $R $H 21630 burst_r4 >> /tmp/lit11195-qa-$H/run-burst-h7.log 2>&1
bash $R $H 21630 burst_r5 >> /tmp/lit11195-qa-$H/run-burst-h7.log 2>&1
bash $R $B 21600 burst_r5 >> /tmp/lit11195-qa-$B/run-burst-h7.log 2>&1
touch /tmp/lit11195-qa-bursts-h7-done
