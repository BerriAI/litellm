#!/bin/bash
# usage: q-streampasses.sh   Two stream passes on the Mac raw logging proxies, base (bm-redact-raw) and head
# (hm-redact-raw) at the same time, each pass stream_reps.py under the names stream_reps2 and stream_reps3.
R=$HOME/rigs/lit11195/qa/r7/mac
for d in stream_reps2 stream_reps3; do
  bash $R/q-run.sh bm-redact-raw 21650 $d >> $R/q-bm-redact-raw/run-sr.log 2>&1 &
  bash $R/q-run.sh hm-redact-raw 21610 $d >> $R/q-hm-redact-raw/run-sr.log 2>&1 &
  wait
done
touch $R/q-streampasses-done
