#!/bin/bash
# up6.sh [legs...]: launch the round's legs and wait for readiness. Needs QA_MASTER, OPENAI_API_KEY, LITELLM_LICENSE.
set -u
RIG=$HOME/rigs/lit11969-qa8
B=$HOME/w/wt-lit11969-qa8-base-ff51dfda
A=$HOME/w/wt-lit11969-qa8-head-215c6368
for T in "$B" "$A"; do
  [ -f "$T/litellm/rust_bridge/_rust.abi3.so" ] || cp "$RIG/so/$(basename "$T").so" "$T/litellm/rust_bridge/_rust.abi3.so"
done
declare -A TREE=([b-env]=$B [b-cfg]=$B [b-unset]=$B [a-env]=$A [a-cfg]=$A [a-unset]=$A)
declare -A PORT=([b-env]=16500 [b-cfg]=16510 [b-unset]=16520 [a-env]=16530 [a-cfg]=16540 [a-unset]=16550)
declare -A FLAG=([b-env]=true [b-cfg]=CONFIG [b-unset]=UNSET [a-env]=true [a-cfg]=CONFIG [a-unset]=UNSET)
LEGS=("$@"); [ ${#LEGS[@]} -eq 0 ] && LEGS=(b-env b-cfg b-unset a-env a-cfg a-unset)
for leg in "${LEGS[@]}"; do
  rm -rf "$RIG/legs/$leg"
  setsid bash "$RIG/launch8.sh" "$leg" "${TREE[$leg]}" "${PORT[$leg]}" "${FLAG[$leg]}" < /dev/null
done
for leg in "${LEGS[@]}"; do
  p=${PORT[$leg]}; ok=0
  for i in $(seq 1 180); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 "http://127.0.0.1:$p/health/readiness")
    [ "$code" = 200 ] && { ok=1; break; }
    sleep 5
  done
  echo "$leg port $p ready=$ok after ~$((i*5))s"
  [ $ok = 1 ] || tail -20 "$RIG/legs/$leg/proxy.log"
done
