#!/usr/bin/env bash
# mlflow_readback.sh -- read the headline traces back from each leg's MLflow server (fed by the OTel Collector).
R=~/rig-qa93c
run() { printf '$ %s\n' "$1"; eval "$1"; }
for leg in base head; do
  ML=$([ $leg = base ] && echo 24660 || echo 24670)
  for c in c01_chat_user_flow c02_chat_blocked c03_bad_key c08_batch_cancel_forged c08b_batch_cancel_plain; do
    f=$R/out-$leg-set2/$c.trace; [ -f $f ] || f=$R/out-$leg-set/$c.trace; [ -f $f ] || continue
    echo; echo "== $leg $c (MLflow :$ML)"
    run "curl -s 'http://127.0.0.1:$ML/ajax-api/3.0/mlflow/get-trace-artifact?request_id=tr-$(cat $f)' | jq -c '.spans[] | select(.kind==\"SPAN_KIND_SERVER\") | {name, status: .status.code, attributes: (.attributes | with_entries(select(.key|startswith(\"litellm.metadata.spend_logs_metadata.\"))))}'"
  done
done
