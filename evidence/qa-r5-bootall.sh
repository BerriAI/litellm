#!/bin/bash
# usage: bootall.sh <base|head> <prefix> <port0> <variant spec>...   spec is mode:variant, e.g. redact:main
# Boots each variant on port0, port0+3, ... with label <prefix>-<mode>-<variant>, then waits for all.
LEG=$1; PREFIX=$2; PORT=$3; shift 3
.venv/bin/prisma generate --schema litellm/proxy/schema.prisma > /tmp/lit11195-qa-prisma-$PREFIX.log 2>&1; echo "prisma generate exit=$?"
PAIRS=()
for spec in "$@"; do
  MODE=${spec%%:*}; VARIANT=${spec##*:}; LABEL=$PREFIX-$MODE-$VARIANT
  bash /tmp/lit11195-qa-boot.sh $LABEL $PORT $MODE $VARIANT $LEG || exit 1
  PAIRS+=("$LABEL:$PORT"); PORT=$((PORT+3))
done
for pair in "${PAIRS[@]}"; do bash /tmp/lit11195-qa-ready.sh ${pair%%:*} ${pair##*:} || exit 1; done
echo "ALL READY $(date -u +%T)"
