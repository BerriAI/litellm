#!/bin/bash
# What Prometheus holds for the keys of cases M1, M2 (key list ["prometheus", 123, null] + x-litellm-disable-callbacks:
# langfuse) and their strings-only twins B1, B2 (key list ["prometheus"] + the same header), on each leg's /metrics.
# Every one of these keys turned Prometheus off, so any litellm_requests_metric_total sample under its alias is a leak.
# Usage: promshot.sh  (needs LITELLM_MASTER_KEY in the environment)
run() { printf '$ %s\n' "$1"; eval "$1"; }
for leg in "Before 54648499a11|27510|r-base" "6981703eec7 (previous head)|27512|r-prev" "After d208bd063d2|27511|r-head"; do
  IFS='|' read -r LABEL PORT NAME <<< "$leg"
  export PORT NAME
  echo "## $LABEL"
  run 'curl -s localhost:$PORT/metrics/ -H "Authorization: Bearer $LITELLM_MASTER_KEY" | grep -E "^litellm_requests_metric_total\{" | grep -E "api_key_alias=\"(M1|M2|B1|B2)-$NAME\"" | sed -E "s/^.*api_key_alias=\"([^\"]*)\".*requested_model=\"([^\"]*)\".*\} (.*)$/\1 requested_model=\2 \3/" | sort; echo "samples: $(curl -s localhost:$PORT/metrics/ -H "Authorization: Bearer $LITELLM_MASTER_KEY" | grep -E "^litellm_requests_metric_total\{" | grep -cE "api_key_alias=\"(M1|M2|B1|B2)-$NAME\"")"'
  echo
done
