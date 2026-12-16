#!/bin/bash
# up9.sh [legs...]: launch the round's legs, wait for readiness, then add the default_user_id proxy_admin row the admin MCP
# server's authorize_admin needs (POST /user/new as the master key). Needs QA_MASTER, OPENAI_API_KEY, LITELLM_LICENSE.
set -u
RIG=$HOME/rigs/lit11969-qa9
B=$HOME/w/wt-lit11969-qa9-base-9abb6b65
A=$HOME/w/wt-lit11969-qa9-head-ce11f7ae
for T in "$B" "$A"; do
  [ -f "$T/litellm/rust_bridge/_rust.abi3.so" ] || cp "$RIG/so/$(basename "$T").so" "$T/litellm/rust_bridge/_rust.abi3.so"
done
declare -A TREE=([b-env]=$B [b-cfg]=$B [b-unset]=$B [a-env]=$A [a-cfg]=$A [a-unset]=$A)
declare -A PORT=([b-env]=17300 [b-cfg]=17310 [b-unset]=17320 [a-env]=17330 [a-cfg]=17340 [a-unset]=17350)
declare -A FLAG=([b-env]=true [b-cfg]=CONFIG [b-unset]=UNSET [a-env]=true [a-cfg]=CONFIG [a-unset]=UNSET)
LEGS=("$@"); [ ${#LEGS[@]} -eq 0 ] && LEGS=(b-env b-cfg b-unset a-env a-cfg a-unset)
for leg in "${LEGS[@]}"; do
  rm -rf "$RIG/legs/$leg"
  setsid bash "$RIG/launch9.sh" "$leg" "${TREE[$leg]}" "${PORT[$leg]}" "${FLAG[$leg]}" < /dev/null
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
  code=$(curl -s -o "$RIG/legs/$leg/user-new.json" -w "%{http_code}" --max-time 30 -X POST "http://127.0.0.1:$p/user/new" -H "Authorization: Bearer $QA_MASTER" -H "Content-Type: application/json" -d '{"user_id":"default_user_id","user_role":"proxy_admin","auto_create_key":false}')
  echo "$leg default_user_id proxy_admin row: HTTP $code"
done
