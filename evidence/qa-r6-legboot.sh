#!/bin/bash
# usage: legboot.sh <base|head> <prefix> <port0> <startup port>   Run from the synced tree root on the VM through cvm run.
# Startup checks first (mistyped no_log_mode, then the exit status probes), then boots the leg's six QA proxies.
LEG=$1; PREFIX=$2; PORT0=$3; SP=$4
echo "######## startup check, no_log_mode: Redact, 2 workers"
bash /tmp/lit11195-qa-startup.sh $PREFIX-startup $SP Redact
echo "######## exit status probes"
[ "$LEG" = head ] && bash /tmp/lit11195-qa-startup_exit.sh $PREFIX-exit1 $((SP+1)) 1 'no_log_mode: Redact'
bash /tmp/lit11195-qa-startup_exit.sh $PREFIX-exit2 $((SP+2)) 2 'callbacks: ["no_such_module.handler"]'
echo "######## boot"
bash /tmp/lit11195-qa-bootall.sh $LEG $PREFIX $PORT0 redact:main redact:raw unset:main redact:v2 unset:v2 redact:extra
