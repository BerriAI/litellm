#!/bin/bash
# up10.sh <phase> [legs...]: launch the phase's legs (inside run10.sh, so they share its process group) and wait for
# readiness. Restores each tree's built Rust module first (a cvm sync deletes it).
set -u
PHASE=$1; shift
RIG=$HOME/rigs/lit11969-qa10
B=$HOME/w/wt-lit11969-qa10-base-f4020428
A=$HOME/w/wt-lit11969-qa10-head-fa318fd9
for T in "$B" "$A"; do
  [ -f "$T/litellm/rust_bridge/_rust.abi3.so" ] || cp "$RIG/so/$(basename "$T").so" "$T/litellm/rust_bridge/_rust.abi3.so"
done
declare -A TREE=([b-env]=$B [b-cfg]=$B [b-unset]=$B [a-env]=$A [a-cfg]=$A [a-unset]=$A)
declare -A PORT=([b-env]=17500 [b-cfg]=17510 [b-unset]=17520 [a-env]=17530 [a-cfg]=17540 [a-unset]=17550)
declare -A FLAG=([b-env]=true [b-cfg]=CONFIG [b-unset]=UNSET [a-env]=true [a-cfg]=CONFIG [a-unset]=UNSET)
LEGS=("$@"); [ ${#LEGS[@]} -eq 0 ] && LEGS=(b-env b-cfg b-unset a-env a-cfg a-unset)
for leg in "${LEGS[@]}"; do
  rm -rf "$RIG/legs/$PHASE/$leg"
  bash "$RIG/launch10.sh" "$leg" "${TREE[$leg]}" "${PORT[$leg]}" "${FLAG[$leg]}" "$PHASE"
done
for leg in "${LEGS[@]}"; do
  p=${PORT[$leg]}; ok=0
  for i in $(seq 1 120); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --noproxy '*' --max-time 5 "http://127.0.0.1:$p/health/readiness")
    [ "$code" = 200 ] && { ok=1; break; }
    sleep 5
  done
  echo "$PHASE/$leg port $p ready=$ok after ~$((i*5))s"
  [ $ok = 1 ] || tail -5 "$RIG/legs/$PHASE/$leg/proxy.log" | cut -c1-200
done
