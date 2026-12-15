#!/bin/bash
# usage: runall.sh <prefix> <port0>   Starts the case drivers on a leg's five QA proxies at once, detached, each proxy's
# drivers in order (the text completion cases first), logging to /tmp/lit11195-qa-<label>/run.log.
P=$1; PORT=$2
go() { setsid nohup bash /tmp/lit11195-qa-run.sh $1 $2 "${@:3}" > /tmp/lit11195-qa-$1/run.log 2>&1 < /dev/null & echo "started $1 on $2: ${*:3}"; }
go $P-redact-main $PORT tc_cases cb_cases cases cases2
go $P-redact-raw $((PORT+3)) tc_cases cb_cases stream_reps post_raw
go $P-unset-main $((PORT+6)) tc_cases cb_cases cases cases2 stream_reps
go $P-redact-v2 $((PORT+9)) v2_cases
go $P-unset-v2 $((PORT+12)) v2_cases
go $P-redact-extra $((PORT+15)) extra_cases
